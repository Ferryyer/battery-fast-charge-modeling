"""Exercise split validation with synthetic cells and re-used pipeline instances."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from battery_modeling import BatteryPipeline, PipelineConfig
from battery_modeling.cli import main
from battery_modeling.demo import make_demo_data
from battery_modeling.io import canonicalise_row, write_csv


def history(bid="X", end=151):
    return [{"battery_id": bid, "cycle": n, "soh": 1 - n * 0.001} for n in (1, 2, 3, end)]


class SplitIntegrityTests(unittest.TestCase):
    def test_conflicting_labels_always_fail_before_fitting(self):
        for first, last in [(False, True), ("测试", "训练集"), ("0.00", 1.0)]:
            rows = history()
            rows[0]["test"] = first
            rows[-1]["测试集"] = last
            for ordered in (rows, list(reversed(rows))):
                with self.subTest(first=first, last=last), self.assertRaisesRegex(ValueError, "conflicting is_test"):
                    BatteryPipeline().load(ordered)

    def test_summary_cannot_disagree_with_cycles_in_either_direction(self):
        for summary_is_test in (True, False):
            cycles = [dict(row, is_test=not summary_is_test) for row in history()]
            with self.assertRaisesRegex(ValueError, "conflicting is_test"):
                BatteryPipeline().load(cycles, [{"battery_id": " X ", "is_test": summary_is_test}])
        with self.assertRaisesRegex(ValueError, "duplicate battery_id"):
            BatteryPipeline().load(history(), [{"battery_id": "X", "is_test": t} for t in (True, False)])

    def test_conflicting_aliases_and_invalid_markers_are_not_training(self):
        for extra in ({"test": "yes"}, {"IS-TEST": "1.0"}, {"预测集": "是"}):
            with self.assertRaisesRegex(ValueError, "conflicting is_test"):
                canonicalise_row(dict(is_test=False, **extra))
        for invalid in (2, 0.5, "maybe", "tset"):
            with self.assertRaisesRegex(ValueError, "invalid is_test"):
                BatteryPipeline().load(history(), [{"battery_id": "X", "is_test": invalid}])

    def test_sparse_test_label_and_future_row_with_missing_soh_are_rejected(self):
        for flag in (True, "true", "Y", " test ", 1.0, "1.00", "测试集"):
            rows = history()
            rows[1]["is_test"] = flag
            rows[-1].pop("soh")
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "leakage-prone"):
                BatteryPipeline().load(rows)
        with self.assertRaisesRegex(ValueError, "integers"):
            BatteryPipeline().load(history(end=150.1), [{"battery_id": "X", "is_test": 1}])

    def test_inferred_and_declared_labels_reach_export_unchanged(self):
        rows = history("A", 150) + history("B", 130) + history("C", 151)
        rows[4]["is_test"] = float("nan")
        rows[5]["is_test"] = "train"
        summary = [{"battery_id": "B", "is_test": ""}, {"battery_id": "C", "is_test": None}]
        pipeline = BatteryPipeline(PipelineConfig(grid_size=3, permutation_count=2)).load(rows, summary)
        expected = {"A": True, "B": False, "C": False}
        self.assertEqual({r["battery_id"]: r["is_test"] for r in pipeline.build_metrics()}, expected)
        self.assertNotIn("is_test", rows[0])
        self.assertEqual(summary[0]["is_test"], "")
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "_plot"):
            output = pipeline.export(directory, data_source="synthetic_demo")
            with (output / "q1_soh_trajectories.csv").open(encoding="utf-8-sig") as handle:
                exported = list(csv.DictReader(handle))
            self.assertEqual(len(exported), len(rows))
            for row in exported:
                self.assertEqual(row["is_test"], str(expected[row["battery_id"]]))

    def test_csv_json_and_in_memory_resolve_the_same_id_and_label(self):
        summary = [{"电池编号": " 7 ", "测试集": 1.0}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_csv(root / "cycles.csv", history("7"))
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            for cycles in (history(7.0), root / "cycles.csv"):
                with self.assertRaisesRegex(ValueError, "leakage-prone"):
                    BatteryPipeline().load(cycles, root / "summary.json")
            path = root / "duplicate.csv"
            path.write_text("battery_id,is_test,is_test\n7,true,false\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate is_test header"):
                BatteryPipeline().load(history("7"), path)

    def test_invalid_reload_cannot_leave_data_available_for_fitting(self):
        pipeline = BatteryPipeline().load(history("A"))
        pipeline.build_metrics()
        with self.assertRaisesRegex(ValueError, "leakage-prone"):
            pipeline.load(history("B"), [{"battery_id": "B", "is_test": "yes"}])
        self.assertFalse(pipeline.records or pipeline.summary or pipeline.cycles or pipeline.metrics)
        with self.assertRaisesRegex(ValueError, "load a valid cycle table"):
            pipeline.run_all()

    def test_second_load_drops_all_previous_outputs_and_surrogate(self):
        config = PipelineConfig(permutation_count=2, grid_size=3)
        pipeline = BatteryPipeline(config).load(*make_demo_data(n_full=5, n_test=0))
        pipeline.run_all()
        self.assertTrue(pipeline.run_sobol_sensitivity(16))
        pipeline.load(history("only", 100))
        self.assertEqual(list(pipeline.records), ["only"])
        self.assertFalse(pipeline.q1 or pipeline.q2 or pipeline.q3 or pipeline.q4)
        self.assertFalse(pipeline.metrics or pipeline.curve_fits)
        self.assertEqual(pipeline.run_sobol_sensitivity(16), [])
        self.assertEqual([m["battery_id"] for m in pipeline.metrics], ["only"])

    def test_check_only_prints_counts_without_fitting_or_writing(self):
        rows = history("one-cell", 150) + history("second-cell", 200) + history("third-cell", 100)
        rows.extend([{"cycle": 1}, {"battery_id": "missing-cycle"}])
        summary = [{"battery_id": "third-cell", "is_test": "train"}, {"battery_id": "unused-cell"}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            argv = ["--cycle-train", str(root / "rows.json"), "--battery-summary", str(root / "summary.json"),
                    "--output-dir", str(root / "unused"), "--check-input"]
            output = io.StringIO()
            with redirect_stdout(output), patch.object(BatteryPipeline, "build_metrics") as fit:
                self.assertEqual(main(argv), 0)
                fit.assert_not_called()
            self.assertFalse((root / "unused").exists())
            self.assertNotIn("-cell", output.getvalue())
            self.assertEqual(json.loads(output.getvalue()), {
                "data_source": "user_provided", "validation_cut": 150, "cycle_rows": 12,
                "skipped_cycle_rows": 2, "unused_summary_rows": 1, "n_batteries": 3,
                "n_train": 2, "n_test": 1, "n_inferred_train": 1, "n_inferred_test": 1,
            })

    def test_check_only_reports_bad_input_instead_of_falling_back_to_demo(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "cycles.json"
            path.write_text(json.dumps([dict(row, is_test=1.0) for row in history()]), encoding="utf-8")
            for extra, message in [([], "leakage-prone"), (["--demo"], "cannot be combined")]:
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as error:
                    main(["--check-input", "--cycle-train", str(path), *extra])
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, err.getvalue())

    def test_smooth_only_input_cannot_pass_the_fit_check_with_no_usable_raw_soh(self):
        rows = [{"battery_id": "A", "cycle": n, "soh_smooth": 1 - n * 0.001} for n in (1, 2, 3)]
        with self.assertRaisesRegex(ValueError, "finite SOH"):
            BatteryPipeline().load(rows)
