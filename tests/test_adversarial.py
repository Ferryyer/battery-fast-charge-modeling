from __future__ import annotations

import unittest

import numpy as np

from battery_modeling.demo import make_demo_data
from battery_modeling.models import fit_power
from battery_modeling.pipeline import BatteryPipeline, PipelineConfig


class AdversarialPipelineTest(unittest.TestCase):
    def test_explicit_training_label_is_not_overridden_by_short_history(self):
        cycles, summary = make_demo_data(n_full=2, n_test=0)
        cycles = [row for row in cycles if row["battery_id"] != "1" or row["cycle"] <= 100]
        pipeline = BatteryPipeline().load(cycles, summary)
        metric = next(row for row in pipeline.build_metrics() if row["battery_id"] == "1")
        self.assertFalse(metric["is_test"])

    def test_future_rows_on_explicit_test_cell_are_rejected(self):
        cycles, summary = make_demo_data(n_full=1, n_test=0)
        summary[0]["is_test"] = True
        with self.assertRaisesRegex(ValueError, "refusing a leakage-prone fit"):
            BatteryPipeline().load(cycles, summary)

    def test_duplicate_cycles_are_rejected(self):
        cycles, summary = make_demo_data(n_full=1, n_test=0)
        cycles.append(dict(cycles[0]))
        with self.assertRaisesRegex(ValueError, "duplicate cycle"):
            BatteryPipeline().load(cycles, summary)

    def test_missing_soh_is_rejected_instead_of_silent_nan_output(self):
        rows = [{"battery_id": "x", "cycle": cycle} for cycle in range(1, 4)]
        with self.assertRaisesRegex(ValueError, "finite SOH"):
            BatteryPipeline().load(rows)

    def test_in_memory_rows_use_same_alias_mapping_as_csv(self):
        rows = [{"电池编号": "x", "循环": cycle, "SOH": 1 - cycle * 0.001} for cycle in range(1, 5)]
        pipeline = BatteryPipeline().load(rows)
        self.assertEqual(len(pipeline.records["x"].rows), 4)

    def test_power_eol_uses_the_declared_analytic_formula(self):
        x = np.arange(1, 101, dtype=float)
        y = 1.02 - 0.002 * x**0.7
        fit = fit_power(x, y)
        intercept, rate, exponent = fit.params
        expected = ((intercept - 0.8) / rate) ** (1 / exponent)
        self.assertAlmostEqual(fit.eol, expected, places=8)

    def test_batch_stratified_permutation_is_repeatable(self):
        rows = [
            {"policy": "A", "batch": "1"}, {"policy": "B", "batch": "1"},
            {"policy": "A", "batch": "2"}, {"policy": "B", "batch": "2"},
        ]
        y = np.array([1.0, 2.0, 1.2, 2.2])
        pipeline = BatteryPipeline(PipelineConfig(permutation_count=99))
        first = pipeline._permutation_group_test(rows, y)
        second = pipeline._permutation_group_test(rows, y)
        self.assertEqual(first, second)

    def test_single_stage_strategy_forces_c2_equal_to_c1(self):
        pipeline = BatteryPipeline()
        self.assertEqual(pipeline._normalise_strategy(5.0, 80, 99.0), (5.0, 0.8, 5.0))
        a = pipeline._time_model({"c1": 5.0, "q1": 0.8, "c2": 3.6}, 0.0)
        b = pipeline._time_model({"c1": 5.0, "q1": 0.8, "c2": 99.0}, 0.0)
        self.assertEqual(a, b)

    def test_q2_refuses_to_report_effects_without_strategy_covariates(self):
        cycles, summary = make_demo_data(n_full=5, n_test=0)
        for row in summary:
            row["c1"] = row["q1"] = row["c2"] = ""
        pipeline = BatteryPipeline().load(cycles, summary)
        self.assertEqual(pipeline.run_q2()["status"], "insufficient_strategy_covariates")
        self.assertEqual(pipeline.q2["effects"], [])

    def test_early_features_tolerate_missing_soh_inside_a_valid_series(self):
        cycles, summary = make_demo_data(n_full=1, n_test=0)
        cycles[20]["soh"] = np.nan
        cycles[20]["soh_smooth"] = np.nan
        pipeline = BatteryPipeline().load(cycles, summary)
        features = pipeline._early_features(pipeline.records["1"], 150)
        self.assertTrue(np.isfinite(features["ir_slope"]))


if __name__ == "__main__":
    unittest.main()
