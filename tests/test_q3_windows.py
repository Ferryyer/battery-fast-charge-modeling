"""Synthetic prefix and holdout checks, including gaps in the cycle index."""

import unittest

import numpy as np

from battery_modeling import BatteryPipeline, PipelineConfig
from battery_modeling.audit import _gpr_coverage_by_battery
from battery_modeling.models import fit_all_curves


def cells(change_tail=False):
    rows = []
    for i, name in enumerate(("A", "B", "C", "D", "T")):
        for cycle in range(1, 81 if name == "T" else 111):
            tail = max(0, cycle - 40) if change_tail and name == "T" else 0
            rows.append({
                "battery_id": name, "cycle": cycle, "is_test": name == "T",
                "soh": 1 - (0.0006 + i * 0.0001) * cycle - 0.002 * tail,
                "ir": 0.02 + 0.001 * i + 0.001 * tail,
                "tavg": 24 + i + tail, "chargetime": 30 + i + tail,
            })
    return rows


def pipeline(rows, windows=(40,)):
    config = PipelineConfig(validation_cut=80, validation_end=110, prediction_windows=windows)
    return BatteryPipeline(config).load(rows)


class ObservationWindowTests(unittest.TestCase):
    def test_test_tail_cannot_affect_any_q3_prediction_or_spread(self):
        original = pipeline(cells())
        changed = pipeline(cells(change_tail=True))
        first, second = original.run_q3(), changed.run_q3()
        # Verify the perturbation actually changed the full-history fit.
        self.assertNotAlmostEqual(original.curve_fits["T"]["linear"].eol,
                                  changed.curve_fits["T"]["linear"].eol)
        for key in ("soh_pred", "soh_pred_sd", "eol", "eol_spread"):
            np.testing.assert_allclose([r[key] for r in first["test_predictions"]],
                                       [r[key] for r in second["test_predictions"]], rtol=0, atol=0, equal_nan=True)
        self.assertEqual(first["selection_source"], "validation")
        self.assertEqual(first["selected_window"], 40)
        self.assertEqual(first["validation"], second["validation"])
        self.assertEqual(len(first["test_predictions"]), 3 * 30)
        self.assertEqual(len(first["early_feature_eol_predictions"]), 1)
        self.assertEqual(first["early_feature_eol_predictions"], second["early_feature_eol_predictions"])
        self.assertEqual(first["early_feature_eol_predictions"][0]["window"], 40)
        for result in (first, second):
            rows = result["test_predictions"]
            self.assertEqual({r["window"] for r in rows}, {40})
            self.assertEqual({r["n_observations"] for r in rows}, {40})
            self.assertEqual({r["last_observed_cycle"] for r in rows}, {40})
            self.assertEqual({r["cycle"] for r in rows}, set(range(81, 111)))
            self.assertAlmostEqual(next(r["soh_pred"] for r in rows if r["method"] == "linear"), 0.919)

    def test_validation_counts_finite_targets_by_cycle_and_not_row_number(self):
        rows = [r for r in cells() if r["cycle"] not in {6, 40, 78, 100}]
        for row in rows:
            if row["cycle"] == 101:
                row["soh"] = None
        model = pipeline(rows)
        q3 = model.run_q3()
        self.assertEqual(len(q3["validation"]), 3)
        for row in q3["validation"]:
            self.assertEqual((row["n_cells"], row["n_points"]), (4, 4 * 67))
        for row in q3["test_predictions"]:
            self.assertEqual((row["n_observations"], row["last_observed_cycle"]), (38, 39))
        coverage = _gpr_coverage_by_battery(model)
        self.assertEqual(len(coverage), 4)
        for row in coverage:
            self.assertEqual((row["window"], row["n_observations"], row["n"]), (40, 38, 28))

    def test_gpr_coverage_matches_an_independent_prefix_fit_on_the_exported_horizon(self):
        rows = [r for r in cells() if r["battery_id"] == "A"]
        for row in rows:
            if 40 < row["cycle"] <= 80:
                row["soh"] -= 0.002 * (row["cycle"] - 40)
        model = pipeline(rows)
        model.run_q3()
        coverage = _gpr_coverage_by_battery(model)[0]
        x = np.arange(1, 41)
        fit = fit_all_curves(x, 1 - 0.0006 * x)["gpr"]
        future = np.arange(81, 111)
        mean, sd = fit.predict_std(future)
        expected = np.sum(np.abs(1 - 0.0006 * future - mean) <= 1.96 * sd)
        self.assertEqual((coverage["n"], coverage["covered"]), (30, expected))

    def test_sparse_test_history_cannot_borrow_later_observations(self):
        rows = [r for r in cells() if r["battery_id"] != "T" or not 2 < r["cycle"] <= 40]
        q3 = pipeline(rows).run_q3()
        self.assertFalse(q3["test_predictions"])
        self.assertEqual((q3["n_test_insufficient"], q3["n_test_predicted"]), (1, 0))
        self.assertEqual(q3["early_feature_eol_predictions"], [])

    def test_cycle_12_interpolation_cannot_use_a_neighbour_beyond_the_window(self):
        rows = [{"battery_id": "1", "cycle": n, "soh": 1 - 0.001 * n, "is_test": True}
                for n in (1, 2, 3, 11, 12, 75)]
        model = pipeline(rows)
        q3 = model.run_q3()
        self.assertAlmostEqual(model._early_features(model.records["1"], 40)["soh_last"], 0.989)
        self.assertEqual((q3["selection_source"], q3["selected_window"]), ("fallback", 40))
        self.assertEqual(q3["test_predictions"][0]["last_observed_cycle"], 11)
        self.assertIn(12, model._window_series(model.records["1"], 75)[0])

    def test_full_trajectory_column_choice_cannot_override_window_observations(self):
        rows = cells()
        for row in rows:
            row["soh_smooth"] = row["soh"] + (0.005 if row["cycle"] <= 40 else 0.2)
        model = pipeline(rows)
        q3 = model.run_q3()
        self.assertEqual(model._soh_column(model.records["T"].rows), "soh")
        first = next(r for r in q3["test_predictions"] if r["method"] == "linear")
        self.assertAlmostEqual(first["soh_pred"], 0.924)

    def test_out_of_range_windows_are_never_selected(self):
        q3 = pipeline(cells(), (40, 90, 40)).run_q3()
        self.assertEqual(q3["selected_window"], 40)
        self.assertEqual(len(q3["validation"]), 3)
        for value in (0, -1, 0.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integers"):
                PipelineConfig(prediction_windows=(value,))
        with self.assertRaisesRegex(ValueError, "validation_end"):
            PipelineConfig(validation_end=150)

    def test_missing_optional_covariates_do_not_invalidate_early_soh_features(self):
        rows = [{key: val for key, val in r.items() if key not in {"ir", "tavg", "chargetime"}}
                for r in cells()]
        q3 = pipeline(rows).run_q3()
        self.assertTrue(np.isfinite(q3["early_feature_eol_predictions"][0]["eol_pred_severson_style"]))


if __name__ == "__main__":
    unittest.main()
