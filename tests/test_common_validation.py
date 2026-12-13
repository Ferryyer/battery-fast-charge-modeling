"""Check Q3 comparisons on matched training cells and forecast targets."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from battery_modeling import BatteryPipeline, PipelineConfig, additional_figures, audit, cli
from battery_modeling.models import fit_all_curves


def pipeline(rows, windows=(40, 80), mode="common"):
    config = PipelineConfig(validation_cut=80, validation_end=110, prediction_windows=windows,
                            q3_validation=mode)
    return BatteryPipeline(config).load(rows)


def piecewise():
    # Three different slopes before and during the 81–110 forecast interval.
    return [{"battery_id": "A", "is_test": False, "cycle": n,
             "soh": 1 - 0.001 * min(n, 60) - 0.00075 * max(0, min(n, 80) - 60)
                    - 0.0002 * max(0, n - 80)} for n in range(1, 111)]


def sparse():
    groups = {
        "A": [1, 4, 30, 55, 79, 81, 82, 110],
        "B": [1, 4, 30, 55, 79, 95, 111],
        "late": [1, 4, 55, 79, 100, 105, 110],
        "short": [1, 4, 30, 55, 79, 81, 105],
        "gap": [1, 4, 30, 55, 79, 111],
        "T": [1, 2, 3, 55, 79],
        "T-short": [1, 2, 55, 79],
    }
    rows = [{"battery_id": name, "is_test": name.startswith("T"), "cycle": n,
             "soh": 1 - n * 0.001} for name, cycles in groups.items() for n in cycles]
    rows.append({"battery_id": "A", "is_test": False, "cycle": 97, "soh": None})
    return rows


class CommonValidationTests(unittest.TestCase):
    def test_rank_uses_the_forecast_interval_while_per_window_behavior_remains_available(self):
        rows = piecewise()
        original = pipeline(rows, mode="per-window").run_q3()
        self.assertEqual(original["selected_window"], 40)
        self.assertEqual({r["n_points"] for r in original["validation"]}, {70, 30})

        common = pipeline(rows).run_q3()
        self.assertEqual(common["selected_window"], 80)
        self.assertEqual(common["validation_mode"], "common")
        self.assertEqual(len(common["validation"]), 6)
        truth = np.array([r["soh"] for r in rows])
        for score in common["validation"]:
            self.assertEqual((score["validation_start"], score["validation_end"]), (81, 110))
            self.assertEqual((score["n_points"], score["n_cells"]), (30, 1))
            n = score["window"]
            fit = fit_all_curves(np.arange(1, n + 1), truth[:n])[score["method"]]
            error = fit.predict(np.arange(81, 111)) - truth[80:]
            self.assertAlmostEqual(score["rmse"], np.sqrt(np.mean(error ** 2)))
            self.assertAlmostEqual(score["mae"], np.mean(np.abs(error)))

    def test_gaps_use_the_same_cells_and_cycles_in_the_preview_scores_and_coverage(self):
        model = pipeline(sparse(), windows=(40, 80, 80, 150))
        for n, ready in ((40, 1), (80, 2)):
            preview = model.q3_window_summary(n)
            self.assertEqual((preview["n_validation_cells"], preview["n_validation_points"]), (2, 4))
            self.assertEqual(preview["n_test_ready"], ready)
        q3 = model.run_q3()
        self.assertEqual(len(q3["validation"]), 6)
        for score in q3["validation"]:
            self.assertEqual((score["n_cells"], score["n_points"]), (2, 4))
        coverage = audit._gpr_coverage_by_battery(model)
        self.assertEqual({r["battery_id"]: r["n"] for r in coverage}, {"A": 3, "B": 1})
        self.assertEqual({r["cycle"] for r in q3["test_predictions"]}, set(range(81, 111)))

    def test_excluded_cells_and_test_data_cannot_change_common_scores(self):
        rows = sparse()
        old = pipeline(rows).run_q3()
        for row in rows:
            if row["is_test"] or row["battery_id"] == "late":
                row["soh"] = 1 - row["cycle"] * 0.0025
        new = pipeline(rows).run_q3()
        for old_score, new_score in zip(old["validation"], new["validation"], strict=True):
            self.assertEqual((old_score["rmse"], old_score["mae"]), (new_score["rmse"], new_score["mae"]))
        self.assertEqual(old["selected_window"], new["selected_window"])

    def test_no_shared_evidence_does_not_switch_to_a_different_validation_rule(self):
        rows = [r for r in sparse() if r["battery_id"] in {"gap", "late", "T"}]
        model = pipeline(rows)
        q3 = model.run_q3()
        self.assertEqual((q3["selection_source"], q3["selected_window"]), ("fallback", 80))
        self.assertEqual(q3["validation"], [])
        self.assertEqual(audit._gpr_coverage_by_battery(model), [])
        self.assertTrue(q3["test_predictions"])
        self.assertEqual(pipeline(rows, mode="per-window").run_q3()["selection_source"], "validation")

    def test_a_failed_prediction_cannot_win_on_a_subset_of_points(self):
        def missing(x, y, **kwargs):
            fits = fit_all_curves(x, y, **kwargs)
            if len(x) == 80:
                fits["power"].predict_fn = lambda cycles: np.where(cycles == 81, np.nan, 1.0)
            return fits

        model = pipeline(piecewise())
        model.build_metrics()
        with patch("battery_modeling.pipeline.fit_all_curves", side_effect=missing):
            q3 = model.run_q3()
        self.assertEqual(q3["incomplete_candidates"], 1)
        self.assertEqual(len(q3["validation"]), 5)
        for row in q3["validation"]:
            self.assertEqual(row["n_points"], 30)
            self.assertNotEqual((row["method"], row["window"]), ("power", 80))

    def test_incomplete_intervals_do_not_produce_a_common_coverage_rate(self):
        model = pipeline(sparse())
        model.run_q3()
        self.assertEqual(sum(r["n"] for r in audit._gpr_coverage_by_battery(model)), 4)
        for invalid in (np.nan, -0.01):
            def missing_sd(x, y, **kwargs):
                fits = fit_all_curves(x, y, **kwargs)
                fn = fits["gpr"].predict_std_fn

                def partial(cycles):
                    mean, std = fn(cycles)
                    return mean, np.where(cycles == 95, invalid, std)

                fits["gpr"].predict_std_fn = partial
                return fits

            with self.subTest(sd=invalid), patch("battery_modeling.audit.fit_all_curves", side_effect=missing_sd):
                self.assertEqual(audit._gpr_coverage_by_battery(model), [])

    def test_invalid_mode_rejected_by_config_and_each_command_before_reading(self):
        with self.assertRaisesRegex(ValueError, "q3_validation"):
            PipelineConfig(q3_validation="auto")
        for command in (cli.main, audit.main, additional_figures.main):
            with self.subTest(command=command.__module__), redirect_stderr(io.StringIO()) as err, \
                 patch.object(BatteryPipeline, "load") as load:
                with self.assertRaises(SystemExit) as exc:
                    command(["--cycle-train", "missing", "--q3-validation", "auto"])
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--q3-validation", err.getvalue())
                load.assert_not_called()

    def test_common_preview_does_not_fit_write_or_print_identifiers(self):
        rows = [{"battery_id": "private-cell", "is_test": False, "cycle": n, "soh": 1 - n * 0.001}
                for n in (1, 10, 45, 70, 150, 151, 199, 202)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out), patch("battery_modeling.pipeline.fit_all_curves") as fit:
                status = cli.main(["--cycle-train", str(path), "--check-input",
                                   "--q3-validation", "common", "--output-dir", tmp])
                fit.assert_not_called()
            self.assertEqual(status, 0)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            self.assertNotIn("private-cell", out.getvalue())
        preview = json.loads(out.getvalue())["q3"]
        self.assertEqual((preview["validation_start"], preview["validation_end"]), (151, 200))
        self.assertEqual([r["window"] for r in preview["windows"]], [50, 100, 125, 150])
        self.assertEqual({r["n_validation_points"] for r in preview["windows"]}, {2})
