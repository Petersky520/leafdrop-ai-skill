"""Sequential replay with blind candidate selection and a separate scoring pass."""
from math import isfinite
from numbers import Integral, Real

import numpy as np

from .mobo import FeatureSpace, acquisition_scores, compute_hypervolume, objective_scaling
from .models import Result


def field_reduction_ledger(
    area_mu, sprays_per_year, baseline_ai_g_per_mu, baseline_retention_pct, optimized_retention_pct,
    ai_price_cny_per_kg, baseline_adjuvant_cost_per_mu=2.5, optimized_adjuvant_cost_per_mu=3.2,
) -> dict:
    """按等效叶面沉积核算有效成分用量、助剂差额和年度净收益。"""
    inputs = {
        "area_mu": area_mu, "sprays_per_year": sprays_per_year, "baseline_ai_g_per_mu": baseline_ai_g_per_mu,
        "baseline_retention_pct": baseline_retention_pct, "optimized_retention_pct": optimized_retention_pct,
        "ai_price_cny_per_kg": ai_price_cny_per_kg, "baseline_adjuvant_cost_per_mu": baseline_adjuvant_cost_per_mu,
        "optimized_adjuvant_cost_per_mu": optimized_adjuvant_cost_per_mu,
    }
    labels = ("种植面积", "每年施用次数", "基准有效成分用量", "基准滞留率", "优化后滞留率",
              "有效成分单价", "基准助剂成本", "优化后助剂成本")
    for name, value, label in zip(inputs, inputs.values(), labels):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
            raise ValueError(f"{label}须为非负有限数值。")
        inputs[name] = float(value)
    if area_mu <= 0 or not isinstance(sprays_per_year, Integral):
        raise ValueError("种植面积须大于 0，每年施用次数须为非负整数。")
    if not (0 < baseline_retention_pct <= 100 and 0 < optimized_retention_pct <= 100):
        raise ValueError("两种配方的滞留率均须大于 0% 且不超过 100%。")
    inputs["sprays_per_year"] = int(sprays_per_year)

    retention_ratio = inputs["baseline_retention_pct"] / inputs["optimized_retention_pct"]
    reduction_ratio = 1 - retention_ratio
    baseline_annual = inputs["baseline_ai_g_per_mu"] * sprays_per_year
    optimized_ai = inputs["baseline_ai_g_per_mu"] * retention_ratio
    annual_saved = baseline_annual * reduction_ratio
    ai_savings = annual_saved / 1000 * inputs["ai_price_cny_per_kg"]
    adjuvant_delta = (inputs["optimized_adjuvant_cost_per_mu"] - inputs["baseline_adjuvant_cost_per_mu"]) * sprays_per_year
    net = ai_savings - adjuvant_delta
    results = {
        "retention_ratio": retention_ratio, "reduction_ratio": reduction_ratio,
        "reduction_ratio_pct": 100 * reduction_ratio, "baseline_annual_ai_g_per_mu": baseline_annual,
        "optimized_ai_g_per_mu": optimized_ai, "annual_saved_g_per_mu": annual_saved,
        "total_saved_kg": annual_saved * area_mu / 1000, "ai_savings_cny_per_mu": ai_savings,
        "adjuvant_delta_cny_per_mu": adjuvant_delta, "net_cny_per_mu": net,
        "total_net_wan_cny": net * area_mu / 10000,
        # Legacy Android field name. Its numerical scale is kg per 10,000 mu.
        "environmental_reduction_mg_per_mu": annual_saved * 10,
        "annual_env_loss_reduction_kg_per_10k_mu": annual_saved * 10,
    }
    if not all(isfinite(value) for value in results.values()):
        raise ValueError("输入数值超出账本的可计算范围。")
    assumptions = (
        "按相同的叶面有效沉积目标 D = 用量 × 滞留率折算。"
        "优化用量等于基准用量乘以基准滞留率与优化滞留率之比。"
        "在目标沉积相同且施用量守恒时，减施量等于未滞留量的减少，"
        "据此估算可能流入土壤或水体的有效成分减量。"
    )
    return {**inputs, **results, "assumptions": assumptions}


STRATEGIES = ("LeafDrop MOBO", "RSM", "OFAT", "Random")


def _desirability(values, observed):
    ideal, span = objective_scaling(observed)
    return np.exp(np.log(np.clip(1.1-(values-ideal)/span, 1e-6, 1)).mean(axis=1))


def _rsm(train, y, pool, nearest, factor_count):
    if len(y) < max(5, factor_count+1) or len(np.unique(train, axis=0)) < 4:
        return nearest.argmax()
    scale = train.std(0)
    scale[scale < 1e-12] = 1
    i, j = np.triu_indices(train.shape[1])

    def expand(x):
        z = (x-train.mean(0))/scale
        return np.column_stack((z, z[:, i]*z[:, j]))

    raw = expand(train)
    design = raw-raw.mean(0)
    dual = np.linalg.solve(design@design.T+np.eye(len(y)), y-y.mean(0))
    pred = (expand(pool)-raw.mean(0)) @ design.T @ dual + y.mean(0)
    return np.lexsort((-nearest, -_desirability(pred, y)))[0]


def _ofat(coords, y, pool, step):
    best = coords[_desirability(y, y).argmax()]
    delta = FeatureSpace.differences(pool, best)
    relaxed, minimum = 0, np.inf
    for offset in range(len(best)):
        axis = (step+offset) % len(best)
        on = delta[:, axis]
        other = np.where(on > 1e-12, delta.sum(1)-on, np.inf)
        choice = np.lexsort((on, other))[0]
        if other[choice] <= 1e-12:
            return choice
        if other[choice] < minimum:
            relaxed, minimum = choice, other[choice]
    return relaxed


def _trace(strategy, initial, budget, rng, x, coords, observe):
    chosen = list(initial)
    remaining = [i for i in range(len(x)) if i not in chosen]
    responses = [observe(i) for i in chosen]
    while len(chosen) < budget:
        observed = np.array(responses)
        if strategy == STRATEGIES[0]:
            scores = acquisition_scores(x[chosen], observed, x[remaining], rng, fast=True)[0]
            pos = scores.argmax()
        elif strategy == "RSM":
            nearest = FeatureSpace.distances(coords[remaining], coords[chosen]).min(1)
            pos = _rsm(x[chosen], observed, x[remaining], nearest, coords.shape[1])
        elif strategy == "OFAT":
            pos = _ofat(coords[chosen], observed, coords[remaining], len(chosen)-len(initial))
        else:
            pos = rng.integers(len(remaining))
        chosen.append(remaining.pop(pos))
        responses.append(observe(chosen[-1]))
    return chosen


def run_benchmark(rows, meta, n_seeds=8, n_budget=16, n_init=4):
    if not (type(n_seeds) is int and 1 <= n_seeds <= 30 and type(n_budget) is int
            and 2 <= n_budget <= len(rows) and type(n_init) is int and n_init >= 2):
        raise ValueError("随机种子数须为 1–30，预算须在 2 和候选池大小之间。")
    n_init = min(n_init, n_budget)
    space = FeatureSpace(meta)
    x, coords = space.encode(rows), space.design(rows)
    goals = meta["objective_cols"]
    signs = np.where(meta["maximize"], -1., 1.)

    def observe(i):
        return np.array([rows[i][g] for g in goals])*signs

    paths, traces, initial_ids = {}, {}, {}
    for seed in range(n_seeds):
        initial = np.random.default_rng(seed).permutation(len(rows))[:n_init].tolist()
        initial_ids[seed] = [rows[i]["run_id"] for i in initial]
        paths[seed], traces[seed] = {}, {}
        for j, name in enumerate(STRATEGIES):
            rng = np.random.default_rng(2026+4*seed+j)
            selected = _trace(name, initial, n_budget, rng, x, coords, observe)
            paths[seed][name] = selected
            traces[seed][name] = [rows[i]["run_id"] for i in selected]

    # Evaluation is deliberately deferred until all paths are frozen.
    full = np.array([observe(i) for i in range(len(rows))])
    ideal, span = objective_scaling(full)
    normalized = (full-ideal)/span
    reference = [1.1]*len(goals)
    hv = compute_hypervolume(normalized, reference)
    curves, summary = {}, {}
    for name in STRATEGIES:
        curves[name] = []
        hits = [None]*n_seeds
        for step in range(n_init, n_budget+1):
            columns = []
            for seed in paths:
                prefix = paths[seed][name][:step]
                volume = compute_hypervolume(normalized[prefix], reference)
                if hits[seed] is None and volume >= .9*hv-1e-12:
                    hits[seed] = step
                columns.append([volume, volume/hv, full[prefix, 0].min(), -full[prefix, 1].min()])
            metrics = dict(step=step)
            for key, data in zip(("hv", "hv_fraction", "min_angle", "best_retention"), np.array(columns).T):
                metrics[key+"_mean"], metrics[key+"_std"] = float(data.mean()), float(data.std())
            metrics["censored_mean_rounds"] = float(np.mean([s or step+1 for s in hits]))
            curves[name].append(metrics)
        reached = [s for s in hits if s]
        summary[name] = dict(hit_steps=hits, mean_rounds=float(np.mean(reached)) if reached else None,
                             success_rate_pct=100*len(reached)/n_seeds,
                             censored_mean_rounds=metrics["censored_mean_rounds"],
                             final_hv_mean=metrics["hv_mean"], final_hv_fraction=metrics["hv_fraction_mean"],
                             final_min_angle_mean=metrics["min_angle_mean"],
                             final_best_retention_mean=metrics["best_retention_mean"])
    for stats in summary.values():
        for key, field, direction in (("experiment_reduction_pct", "censored_mean_rounds", -1),
                                      ("hypervolume_gain_pct", "final_hv_mean", 1),
                                      ("angle_reduction_pct", "final_min_angle_mean", -1)):
            baseline = summary["Random"][field]
            stats[key] = direction*100*(stats[field]/baseline-1) if baseline else None
    return Result(summary=summary, curves=curves, traces=traces, initial_run_ids=initial_ids,
                  full_hypervolume=hv, target_fraction=.9, target_volume=.9*hv, reference=reference,
                  n_init=n_init, n_seeds=n_seeds, n_budget=n_budget, objectives=goals)
