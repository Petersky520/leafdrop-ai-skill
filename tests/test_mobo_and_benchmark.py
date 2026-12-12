import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leafdrop-ai" / "scripts"))

from copy import deepcopy
from math import exp, sqrt

import numpy as np

from leafdrop_core.benchmark_ledger import STRATEGIES, field_reduction_ledger, run_benchmark
from leafdrop_core.formulation_db import is_high_risk_adjuvant, load_builtin_dataset
from leafdrop_core.mobo import (GaussianProcessRegressor, MultiObjectiveBayesianOptimizer,
                                compute_hypervolume, compute_pareto_mask, hypervolume_gain)


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.meta = load_builtin_dataset()

    def test_pareto_ties_and_direction(self):
        points = [[1, 2], [2, 3], [2, 1], [1, 2]]
        mask = compute_pareto_mask(points, [False, True])
        np.testing.assert_array_equal(mask, [True, True, False, True])
        self.assertRaises(ValueError, compute_pareto_mask, [[np.nan, 1]], [False, True])

    def test_exact_areas_and_volumes(self):
        self.assertEqual(compute_hypervolume([[1, 2], [2, 1]], [3, 3]), 3)
        self.assertEqual(compute_hypervolume([[1, 2, 1], [2, 1, 2]], [3, 3, 3]), 5)
        rng = np.random.default_rng(3)
        for dim in (2, 3):
            ref = np.full(dim, 5)
            points = rng.integers(0, 7, size=(15, dim))
            cells = np.indices((5,)*dim).reshape(dim, -1).T
            exact = np.any((cells[:, None] >= points).all(2), axis=1).sum()
            self.assertEqual(compute_hypervolume(points, ref), exact)
            old = compute_hypervolume(points[:4], ref)
            gains = hypervolume_gain(points[4:], points[:4], ref)
            for x, gain in zip(points[4:], gains):
                self.assertGreaterEqual(gain, 0)
                self.assertAlmostEqual(old+gain, compute_hypervolume(np.vstack((points[:4], x)), ref))

    def test_gp_kernel_training_duplicates_and_determinism(self):
        x = np.linspace(0, 1, 12)[:, None]
        x[0] = x[1]
        y = np.sin(5*x[:, 0])
        gp = GaussianProcessRegressor().fit(x, y)
        self.assertAlmostEqual(gp.matern52(1.), (1+sqrt(5)+5/3)*exp(-sqrt(5)))
        self.assertTrue(np.isfinite(gp.log_marginal_likelihood_))
        mean, std = gp.predict(x)
        self.assertLess(abs(y-mean).mean(), .04)
        self.assertTrue((std >= 0).all())
        np.testing.assert_allclose(mean, GaussianProcessRegressor().fit(x, y).predict(x)[0])
        flat = GaussianProcessRegressor().fit(x, np.ones(len(x)))
        np.testing.assert_allclose(flat.predict(x)[0], 1)

    def test_both_acquisitions_exclusions_and_grid(self):
        for acq in ("ehvi_mc", "parego"):
            optimizer = MultiObjectiveBayesianOptimizer(self.meta, acquisition=acq, allow_silicone=False,
                                                        manual_excluded=["APG-0810"])
            result = optimizer.suggest(self.rows, 3, ("adjuvant_pct", "oil_phase_pct", "contact_angle_deg"))
            self.assertEqual(len(result.recommendations), 3)
            self.assertAlmostEqual(sum(result.feature_importance.values()), 1)
            self.assertEqual(np.shape(result.surface["grid"]), (25, 25))
            for name, func in (("minimum", np.min), ("maximum", np.max)):
                self.assertEqual(result.surface[name]["contact_angle_deg"], func(result.surface["grid"]))
            for rec in result.recommendations:
                k = rec["params"]["adjuvant_type"]
                self.assertFalse(is_high_risk_adjuvant(k))
                self.assertNotIn(k, ("trisiloxane_silwet", "apg_0810"))
                self.assertEqual(set(rec["params"]), set(self.meta["feature_cols"]))
                self.assertGreaterEqual(rec["nearest_distance"], .035)
                self.assertGreaterEqual(rec["expected_gain"], 0)
                self.assertTrue(rec["reason"])
                for pred in rec["predictions"].values():
                    self.assertAlmostEqual(pred["ci95"][1]-pred["mean"], 1.96*pred["std"])

    def test_switches_and_empty_candidates(self):
        with self.assertRaisesRegex(ValueError, "没有合法候选"):
            MultiObjectiveBayesianOptimizer(self.meta, manual_excluded=self.meta["feature_specs"][0]["choices"])
        for primary, eco in ((False, True), (True, False), (False, False)):
            opt = MultiObjectiveBayesianOptimizer(self.meta, include_primary=primary, include_eco_cost=eco)
            self.assertEqual(len(opt.suggest(self.rows, 1).objectives), 1+primary+eco)
        self.assertRaises(ValueError, opt.suggest, self.rows, 6)

    def test_backtest_future_counterfactual_and_prefixes(self):
        result = run_benchmark(self.rows, self.meta, n_seeds=2, n_budget=10)
        self.assertEqual(tuple(result.summary), STRATEGIES)
        for name in STRATEGIES:
            path = result.traces[0][name]
            self.assertEqual(path[:4], result.initial_run_ids[0])
            self.assertEqual(len(set(path)), 10)
            # Perturb every response unavailable after observation six, including
            # trial seven's value. Its choice must still be identical.
            altered = deepcopy(self.rows)
            for r in altered:
                if r["run_id"] not in path[:6]:
                    for k in self.meta["objective_cols"]:
                        r[k] *= .025*r["run_id"]
            repeat = run_benchmark(altered, self.meta, n_seeds=1, n_budget=7)
            self.assertEqual(repeat.traces[0][name], path[:7])
            curve = result.curves[name]
            fractions = [m["hv_fraction_mean"] for m in curve]
            self.assertTrue(np.all(np.diff(fractions) >= -1e-10))
            self.assertLessEqual(fractions[-1], 1.0000001)
            stats = result.summary[name]
            self.assertEqual(stats["censored_mean_rounds"], np.mean([s or 11 for s in stats["hit_steps"]]))
            self.assertEqual(stats["final_hv_fraction"], fractions[-1])

    def test_budget_edges(self):
        for seeds, budget in ((0, 4), (31, 4), (1, 33), (1, 1)):
            self.assertRaises(ValueError, run_benchmark, self.rows, self.meta, seeds, budget)
        self.assertEqual(run_benchmark(self.rows, self.meta, 1, 2).n_init, 2)

    def test_ledger_conservation_and_costs(self):
        r = field_reduction_ledger(1200, 4, 25, 30, 50, 250, 2, 3)
        self.assertAlmostEqual(25*30, r["optimized_ai_g_per_mu"]*50)
        self.assertAlmostEqual(r["reduction_ratio_pct"], 40)
        self.assertAlmostEqual(r["total_saved_kg"], 48)
        self.assertAlmostEqual(r["net_cny_per_mu"], 6)
        self.assertAlmostEqual(r["total_net_wan_cny"], .72)
        self.assertEqual(r["environmental_reduction_mg_per_mu"], r["annual_saved_g_per_mu"]*10)
        self.assertLess(field_reduction_ledger(1, 1, 1, 60, 40, 10)["annual_saved_g_per_mu"], 0)
        for inputs in ((0, 2, 5, 30, 50, 2), (1, 2.5, 5, 30, 50, 2), (1, 2, 5, 0, 50, 2)):
            self.assertRaises(ValueError, field_reduction_ledger, *inputs)
