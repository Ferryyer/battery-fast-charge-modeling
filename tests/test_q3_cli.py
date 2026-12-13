"""Check fixed Q3 cutoffs across the three user-facing commands."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from battery_modeling import (
    BatteryPipeline,
    PipelineConfig,
    additional_figures,
    audit,
    cli,
)


class FixedObservationWindowTests(unittest.TestCase):
    def test_argument_applies_to_all_commands_before_loading(self):
        tables = ["--cycle-train", "cycles.csv", "--battery-summary", "summary.csv", "--output-dir", "unused"]
        for command in (cli.main, audit.main, additional_figures.main):
            with self.subTest(command=command.__module__), \
                 patch.object(BatteryPipeline, "load", autospec=True, side_effect=RuntimeError("stop")) as load:
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    command([*tables, "--threshold", "0.9", "--q3-window", "75", "--q3-validation", "common"])
                config = load.call_args.args[0].config
                self.assertEqual(config.prediction_windows, (75,))
                self.assertEqual((config.validation_cut, config.validation_end), (150, 200))
                self.assertEqual(config.threshold, 0.9)
                self.assertEqual(config.q3_validation, "common")

    def test_invalid_cutoffs_rejected_before_any_file_io(self):
        tables = ["--cycle-train", "missing.csv", "--battery-summary", "missing.csv", "--output-dir", "unused"]
        for command in (cli.main, audit.main, additional_figures.main):
            for value in ("-1", "0", "10.5", "151", "bad"):
                with self.subTest(command=command.__module__, value=value), \
                     patch.object(BatteryPipeline, "load") as load, redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as error:
                        command([*tables, "--q3-window", value])
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn("--q3-window", err.getvalue())
                    load.assert_not_called()

    def test_default_candidates_and_validation_cut_are_independent_of_the_requested_window(self):
        for cutoff in (1, 75, 150, None):
            with self.subTest(cutoff=cutoff):
                args = cli.build_parser().parse_args([] if cutoff is None else ["--q3-window", str(cutoff)])
                config = cli.model_config(args)
                self.assertEqual(config.prediction_windows, (50, 100, 125, 150) if cutoff is None else (cutoff,))
                self.assertEqual(config.validation_cut, 150)
                self.assertEqual(config.q3_validation, "per-window")

    def test_check_counts_eligible_prefixes_and_gaps_without_fitting_or_writing(self):
        groups = {
            "full": (False, [1, 3, 4, 5, 79, 99, 198, 200]),
            "short": (False, [1, 3, 4, 199]),
            "valid-test": (True, [1, 2, 3, 150]),
            "sparse-test": (True, [1, 3, 100, 150]),
        }
        rows = [{"battery_id": name, "is_test": is_test, "cycle": n, "soh": 1 - n * 0.0009}
                for name, (is_test, cycles) in groups.items() for n in cycles]
        rows.append({"battery_id": "full", "cycle": 190, "soh": None})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "cycles.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out), patch("battery_modeling.pipeline.fit_all_curves") as fit:
                status = cli.main(["--cycle-train", str(path), "--q3-window", "75", "--check-input",
                                   "--output-dir", str(root / "unused")])
                fit.assert_not_called()
            self.assertEqual(status, 0)
            self.assertEqual(list(root.iterdir()), [path])
            self.assertNotIn("valid-test", out.getvalue())
        preview = json.loads(out.getvalue())["q3"]
        self.assertEqual(preview, {"window": 75, "n_test_ready": 1, "n_test_insufficient": 1,
                                   "n_validation_cells": 1, "n_validation_points": 4})
        q3 = BatteryPipeline(PipelineConfig(prediction_windows=(75,))).load(rows).run_q3()
        self.assertEqual(q3["n_test_predicted"], preview["n_test_ready"])
        self.assertEqual(q3["n_test_insufficient"], preview["n_test_insufficient"])
        for row in q3["validation"]:
            self.assertEqual((row["n_cells"], row["n_points"]),
                             (preview["n_validation_cells"], preview["n_validation_points"]))

    def test_requested_window_cannot_relabel_or_unblock_a_test_leak(self):
        rows = [{"battery_id": "T", "cycle": n, "is_test": True, "soh": 1 - n * 0.001}
                for n in (1, 2, 3, 151)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                cli.main(["--cycle-train", str(path), "--q3-window", "75", "--check-input"])
            self.assertIn("leakage-prone", err.getvalue())

    def test_api_rejects_invalid_windows_and_unloaded_data(self):
        pipeline = BatteryPipeline(PipelineConfig(validation_cut=65))
        with self.assertRaisesRegex(ValueError, "load"):
            pipeline.q3_window_summary(50)
        pipeline.load([{"battery_id": "T", "cycle": n, "soh": 1 - n * 0.0008} for n in (1, 2, 3)])
        for value in (66, 0, -1, True, 4.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "validation_cut"):
                pipeline.q3_window_summary(value)


if __name__ == "__main__":
    unittest.main()
