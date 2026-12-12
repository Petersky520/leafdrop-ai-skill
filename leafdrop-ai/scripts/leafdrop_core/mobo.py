"""NumPy Gaussian processes, mixed design space and exact dominated volumes."""
from math import erf, pi, sqrt

import numpy as np

from .formulation_db import ADJUVANT_DESCRIPTORS, get_adjuvant, is_high_risk_adjuvant
from .models import Result


def _numeric(values, label):
    try:
        points = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label}必须为有限数值。") from error
    if not np.isfinite(points).all():
        raise ValueError(f"{label}必须为有限数值。")
    return points


def compute_pareto_mask(objectives: np.ndarray, maximize: list[bool]) -> np.ndarray:
    """返回未被严格支配的行掩码，保留并列的非支配点。"""
    points = _numeric(objectives, "Pareto 目标")
    directions = np.asarray(maximize, dtype=bool)
    if points.ndim != 2 or directions.shape != (points.shape[1],) or not len(directions):
        raise ValueError("目标矩阵列数必须与优化方向数量一致。")
    points = points * np.where(directions, -1, 1)
    return np.array([
        not np.any(np.all(points <= row, axis=1) & np.any(points < row, axis=1))
        for row in points
    ], dtype=bool)


def _hypervolume_inputs(points_min, ref_point, dimensions):
    points = _numeric(points_min, "超体积目标")
    reference = _numeric(ref_point, "超体积参考点")
    if points.shape == (0,):
        points = points.reshape(0, dimensions)
    if reference.shape != (dimensions,) or points.ndim != 2 or points.shape[1] != dimensions:
        raise ValueError("超体积点与参考点维数不一致。")
    return points[np.all(points < reference, axis=1)], reference


def compute_hypervolume_2d(points_min: np.ndarray, ref_point: tuple[float, float]) -> float:
    """计算二维最小化空间中支配矩形的精确并集面积。"""
    points, reference = _hypervolume_inputs(points_min, ref_point, 2)
    if not len(points):
        return 0.0
    ordered = points[np.lexsort((points[:, 1], points[:, 0]))]
    previous_y = np.r_[reference[1], np.minimum.accumulate(ordered[:-1, 1])]
    return float(np.dot(reference[0] - ordered[:, 0], np.maximum(previous_y - ordered[:, 1], 0)))


def compute_hypervolume(points_min: np.ndarray, ref_point) -> float:
    """精确计算二维面积或逐层求和的三维支配体积。"""
    reference = _numeric(ref_point, "超体积参考点")
    if reference.shape == (2,):
        return compute_hypervolume_2d(points_min, reference)
    points, reference = _hypervolume_inputs(points_min, reference, 3)
    if not len(points):
        return 0.0
    front = points[compute_pareto_mask(points, [False] * 3)]
    edges = np.r_[np.unique(front[:, 0]), reference[0]]
    return float(sum(
        (right - left) * compute_hypervolume_2d(front[front[:, 0] <= left, 1:], reference[1:])
        for left, right in zip(edges[:-1], edges[1:])
    ))


def _stairs(points, reference):
    """沿第一维分段给出未被支配区域的第二维上界。"""
    left, ceiling = -np.inf, reference[1]
    for right, value in points[np.lexsort((points[:, 1], points[:, 0]))]:
        if value < ceiling:
            yield left, right, ceiling
            left, ceiling = right, value
    yield left, reference[0], ceiling


def hypervolume_gain(samples, observed, reference):
    """精确计算每个候选相对于已观测前沿的新增支配体积。"""
    reference = _numeric(reference, "超体积参考点")
    samples = _numeric(samples, "候选目标")
    if reference.shape not in ((2,), (3,)) or samples.ndim == 0 or samples.shape[-1] != len(reference):
        raise ValueError("新增超体积要求候选与参考点具有相同的二维或三维目标。")
    points, reference = _hypervolume_inputs(observed, reference, len(reference))
    if len(points):
        points = points[compute_pareto_mask(points, [False] * len(reference))]

    def width(value, lower, upper):
        return np.maximum(upper - np.maximum(value, lower), 0)

    gain = np.zeros(samples.shape[:-1])
    if len(reference) == 2:
        for lower, upper, ceiling in _stairs(points, reference):
            gain += width(samples[..., 0], lower, upper) * np.maximum(ceiling - samples[..., 1], 0)
        return gain
    edges = np.r_[-np.inf, np.unique(points[:, 0]), reference[0]]
    for left, right in zip(edges[:-1], edges[1:]):
        x_width = width(samples[..., 0], left, right)
        covering = points[points[:, 0] <= left, 1:]
        for lower, upper, ceiling in _stairs(covering, reference[1:]):
            gain += x_width * width(samples[..., 1], lower, upper) * np.maximum(ceiling - samples[..., 2], 0)
    return gain


def objective_scaling(values_min):
    """求观测目标的理想点及尺度，为恒定目标保留有限的正尺度。"""
    values = _numeric(values_min, "观测目标")
    if values.ndim != 2 or not values.size:
        raise ValueError("目标归一化需要非空的二维矩阵。")
    ideal = values.min(axis=0)
    span = np.ptp(values, axis=0)
    return ideal, np.where(span > 0, span, np.maximum(1, np.abs(ideal) * .05))



class GaussianProcessRegressor:
    """Standardized ARD Matern 5/2 GP with log-space multistart search."""

    def __init__(self, random_state=42, restarts=2, sweeps=4):
        self.random_state, self.restarts, self.sweeps = random_state, restarts, sweeps

    @staticmethod
    def matern52(distance):
        z = np.sqrt(5)*np.asarray(distance)
        return (1+z+z*z/3)*np.exp(-z)

    def _likelihood(self, logs):
        coef = np.exp(logs)
        matrix = coef[0]*self.matern52(np.sqrt(self.squared @ (coef[1:-1]**-2)))
        for jitter in (1e-10, 1e-8, 1e-6, .0001, .01):
            try:
                lower = np.linalg.cholesky(matrix + np.eye(len(matrix))*(coef[-1]+jitter))
                z = np.linalg.solve(lower, self.y)
                value = -.5*(z@z + len(z)*np.log(2*pi)) - np.log(np.diag(lower)).sum()
                return value, lower, z
            except np.linalg.LinAlgError:
                continue
        return -np.inf, None, None

    def fit(self, X, y):
        X, y = _numeric(X, "特征"), _numeric(y, "目标")
        if X.ndim != 2 or not X.size or y.shape != (len(X),):
            raise ValueError("训练特征和目标维数不一致。")
        self.center, self.scale = X.mean(0), X.std(0)
        self.scale[self.scale < 1e-12] = 1
        self.x = (X-self.center)/self.scale
        self.offset, self.amplitude = y.mean(), y.std() if y.std() > 1e-12 else 1
        self.y = (y-self.offset)/self.amplitude
        self.squared = (self.x[:, None, :] - self.x)**2
        rng = np.random.default_rng(self.random_state)
        initial = np.r_[0., np.full(X.shape[1], .7), -5.]
        best = -np.inf
        for start in range(self.restarts):
            p = initial.copy() if not start else initial+rng.uniform(-1, 1, len(initial))
            score = self._likelihood(p)[0]
            for step in np.geomspace(1.35, .18, self.sweeps):
                for i in rng.permutation(len(p)):
                    base = p[i]
                    for sign in (-1, 1):
                        q = p.copy()
                        q[i] = np.clip(base+sign*step, -14 if i == len(p)-1 else -4, 0 if i == len(p)-1 else 5)
                        candidate = self._likelihood(q)[0]
                        if candidate > score:
                            p, score = q, candidate
            if score > best:
                best, optimum = score, p
        if not np.isfinite(best):
            raise ValueError("无法稳定分解协方差矩阵。")
        self.log_marginal_likelihood_, self.L, z = self._likelihood(optimum)
        self.alpha = np.linalg.solve(self.L.T, z)
        self.signal, *lengths, self.noise_level = np.exp(optimum)
        self.length_scales = np.array(lengths)
        return self

    def predict(self, X, return_std=True):
        x = (_numeric(X, "预测输入")-self.center)/self.scale
        delta = (x[:, None, :]-self.x)/self.length_scales
        cross = self.signal*self.matern52(np.linalg.norm(delta, axis=2))
        mean = self.offset+self.amplitude*(cross @ self.alpha)
        if not return_std:
            return mean
        projected = np.linalg.solve(self.L, cross.T)
        var = np.maximum(0, self.signal+self.noise_level-(projected**2).sum(0))
        return mean, self.amplitude*np.sqrt(var)


class FeatureSpace:
    def __init__(self, meta):
        self.cat, *self.numeric = meta["feature_specs"]
        self.name = self.cat["name"]
        keys = self.cat["choices"]
        known = {k: [get_adjuvant(k)[d] for d in ADJUVANT_DESCRIPTORS] for k in keys if get_adjuvant(k)}
        unknown = [k for k in keys if k not in known]
        center = np.mean(list(known.values()), axis=0) if known else []
        self.encoding = {k: np.r_[known.get(k, center), [float(k == u) for u in unknown]] for k in keys}

    def design(self, rows):
        return np.array([[self.cat["choices"].index(r[self.name]),
                          *((r[s["name"]]-s["low"])/(s["high"]-s["low"]) for s in self.numeric)]
                         for r in rows])

    def encode(self, rows):
        return np.column_stack(([self.encoding[r[self.name]] for r in rows], self.design(rows)[:, 1:]))

    @staticmethod
    def differences(a, b):
        diff = abs(a-b)
        diff[..., 0] = diff[..., 0] != 0
        return diff

    @classmethod
    def distances(cls, a, b):
        return np.sqrt(np.mean(cls.differences(a[:, None], b)**2, axis=-1))

    def candidates(self, rng, choices, rows, mask, count=640):
        # Stratify each continuous axis, then refine near observed Pareto points.
        design = np.column_stack([(rng.permutation(count)+rng.random(count))/count for _ in self.numeric])
        parents = self.design(rows)[mask, 1:]
        local = parents[rng.integers(len(parents), size=count//2)]
        design = np.vstack([design, np.clip(local+rng.normal(0, .09, local.shape), 0, 1)])
        return [{self.name: choices[i % len(choices)],
                 **{s["name"]: float(s["low"]+v*(s["high"]-s["low"])) for s, v in zip(self.numeric, p)}}
                for i, p in enumerate(design)]


def acquisition_scores(train, observed, candidates, rng, acquisition="ehvi_mc", fast=False):
    """Only observed responses enter normalization, GP fitting and scoring."""
    ideal, span = objective_scaling(observed)
    y = (observed-ideal)/span

    def fit(target):
        return GaussianProcessRegressor(int(rng.integers(2**31)), sweeps=1 if fast else 4).fit(train, target)

    models = [fit(col) for col in y.T]
    mean, std = (np.column_stack(parts) for parts in zip(*(m.predict(candidates) for m in models)))
    if acquisition == "parego":
        weighted = y*rng.dirichlet(np.ones(y.shape[1]))
        scalar = weighted.max(1)+.05*weighted.sum(1)
        pred, sd = fit(scalar).predict(candidates)
        delta = scalar.min()-pred
        z = delta/np.maximum(sd, 1e-14)
        cdf = .5*(1+np.array([erf(a/sqrt(2)) for a in z]))
        scores = np.maximum(0, delta*cdf+sd*np.exp(-.5*z*z)/sqrt(2*pi))
    elif acquisition == "ehvi_mc":
        draws = rng.standard_normal((32, y.shape[1]))
        samples = mean[:, None]+std[:, None]*np.vstack([draws, -draws])
        if y.shape[1] == 1:
            scores = np.maximum(0, y.min()-samples[:, :, 0]).mean(1)
        else:
            scores = hypervolume_gain(samples, y, np.full(y.shape[1], 1.1)).mean(1)
    else:
        raise ValueError("未知采集函数。")
    return scores, ideal+mean*span, std*span, models, ideal, span


class MultiObjectiveBayesianOptimizer:
    def __init__(self, meta, *, include_primary=True, include_eco_cost=True, acquisition="ehvi_mc",
                 auto_exclude_high_risk=True, allow_silicone=True, manual_excluded=(), random_state=42):
        self.meta, self.space = meta, FeatureSpace(meta)
        self.goals = [g for g, use in zip(meta["objective_cols"], (True, include_primary, include_eco_cost)) if use]
        self.sign = np.array([-1 if meta["objective_directions"][g] else 1 for g in self.goals])
        self.seed, self.acquisition = random_state, acquisition
        excluded = {(get_adjuvant(k) or {"key": k})["key"] for k in manual_excluded}
        if excluded - set(self.space.cat["choices"]):
            raise ValueError("排除列表含当前案例以外的材料。")
        self.choices = [k for k in self.space.cat["choices"] if k not in excluded
                        and (not auto_exclude_high_risk or not is_high_risk_adjuvant(k))
                        and (allow_silicone or k != "trisiloxane_silwet")]
        if not self.choices:
            raise ValueError("排除后没有合法候选助剂或壁材，请调整约束。")

    def suggest(self, rows, batch_size=3, surface=None):
        if type(batch_size) is not int or not 1 <= batch_size <= 5:
            raise ValueError("批量须为 1 至 5 的整数。")
        if len(rows) < 2:
            raise ValueError("寻优需要至少两条试验。")
        rng = np.random.default_rng(self.seed)
        x = self.space.encode(rows)
        y = np.array([[r[g] for g in self.goals] for r in rows])*self.sign
        mask = compute_pareto_mask(y, [False]*len(self.goals))
        pool = self.space.candidates(rng, self.choices, rows, mask)
        px, coords = self.space.encode(pool), self.space.design(pool)
        nearest = self.space.distances(coords, self.space.design(rows)).min(1)
        available = nearest >= .035
        recommendations = []
        for step in range(batch_size):
            if not available.any():
                raise ValueError("可用候选不足，请减少批量。")
            score, mean, std, models, ideal, span = acquisition_scores(x, y, px, rng, self.acquisition)
            if step == 0:
                self.models, self.ideal, self.span = models, ideal, span
                base_mean, base_std = mean*self.sign, std
            i = int(np.argmax(np.where(available, score, -np.inf)))
            predictions = {g: dict(mean=float(mu), std=float(sd), ci95=[float(mu-1.96*sd), float(mu+1.96*sd)])
                           for g, mu, sd in zip(self.goals, base_mean[i], base_std[i])}
            distance = float(nearest[i])
            gain = float(score[i])
            kind = "预期超体积增益" if self.acquisition == "ehvi_mc" and len(self.goals) > 1 else "标量化预期增益"
            recommendations.append(dict(params=pool[i], predictions=predictions, expected_gain=gain,
                                        nearest_distance=distance,
                                        reason=f"{kind} {gain:.5g}，距最近试验 {distance:.3f}，建议实测复核。"))
            # Kriging believer: use a virtual observation, never an unobserved response.
            x, y = np.vstack((x, px[i])), np.vstack((y, mean[i]))
            available &= self.space.distances(coords, coords[i:i+1])[:, 0] >= .07
        importance = np.mean([1/m.length_scales for m in self.models], axis=0)
        split = len(importance)-len(self.space.numeric)
        weights = np.r_[np.linalg.norm(importance[:split]), importance[split:]]
        result = Result(recommendations=recommendations, objectives=self.goals, acquisition=self.acquisition,
                        pareto_run_ids=[r["run_id"] for r, keep in zip(rows, mask) if keep],
                        feature_importance=dict(zip(self.meta["feature_cols"], (weights/weights.sum()).tolist())))
        if surface:
            result["surface"] = self.predict_surface(*surface, anchor=recommendations[0]["params"])
        return result

    def predict_surface(self, x, y, target, anchor):
        specs = {s["name"]: s for s in self.space.numeric}
        if x == y or x not in specs or y not in specs or target not in self.goals:
            raise ValueError("响应面需要两个不同连续因子及一个已启用目标。")
        xs, ys = [np.linspace(specs[k]["low"], specs[k]["high"], 25).tolist() for k in (x, y)]
        grid = [{**anchor, x: a, y: b} for b in ys for a in xs]
        j = self.goals.index(target)
        values = self.models[j].predict(self.space.encode(grid), False)
        values = (values*self.span[j]+self.ideal[j])*self.sign[j]

        def point(i):
            return {x: grid[i][x], y: grid[i][y], target: float(values[i])}

        return dict(x=x, y=y, target=target, x_values=xs, y_values=ys, anchor=anchor,
                    grid=values.reshape(25, 25).tolist(), minimum=point(values.argmin()), maximum=point(values.argmax()))
