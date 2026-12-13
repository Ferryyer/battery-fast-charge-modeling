"""Check model estimates against known curves and reports against the input rows."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from battery_modeling import BatteryPipeline, PipelineConfig
from battery_modeling.additional_figures import export_additional_figures
from battery_modeling.audit import _pooled_coverage, run_adversarial_audit
from battery_modeling.cli import build_parser
from battery_modeling.demo import make_demo_data
from battery_modeling.models import fit_power


class EolReportingTests(unittest.TestCase):
    def test_threshold_applies_to_all_fits_including_truncation_and_validation(self):
        cycles = [{"battery_id": bid, "cycle": n, "soh": 1 - 0.001 * n, "is_test": bid == "T"}
                  for bid, end in (("A", 110), ("T", 80)) for n in range(1, end + 1)]
        for threshold, expected in ((0.8, 200), (0.9, 100), (0.95, 50)):
            with self.subTest(threshold=threshold):
                config = PipelineConfig(threshold=threshold, validation_cut=80, validation_end=110,
                                        prediction_windows=(40, 80))
                pipeline = BatteryPipeline(config).load(cycles)
                for metric in pipeline.build_metrics():
                    for name in ("linear", "power", "gpr"):
                        self.assertAlmostEqual(metric[f"eol_{name}"], expected, places=4)
                for row in pipeline.sensitivity_soh_truncation():
                    self.assertAlmostEqual(row["eol_median_truncated"], expected, places=4)
                q3 = pipeline.run_q3()
                self.assertEqual(len(q3["validation"]), 6)
                for row in q3["validation"]:
                    self.assertAlmostEqual(row["eol_proxy_mae"], 0, places=4)
                self.assertEqual(len(q3["test_predictions"]), 3 * 30)
                for row in q3["test_predictions"]:
                    self.assertAlmostEqual(row["eol"], expected, places=4)

    def test_power_fallback_uses_the_requested_threshold(self):
        x = np.arange(1, 50, dtype=float)
        with patch("battery_modeling.models.least_squares", side_effect=RuntimeError):
            self.assertAlmostEqual(fit_power(x, 1 - 0.001 * x, threshold=0.9).eol, 100)

    def test_cli_and_api_accept_soh_fractions(self):
        self.assertEqual(build_parser().parse_args([]).threshold, 0.8)
        self.assertEqual(build_parser().parse_args(["--threshold", "0.915"]).threshold, 0.915)
        for invalid in (0, -0.5, 80, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "SOH fraction"):
                PipelineConfig(threshold=invalid)

    def test_raw_downward_crossings_count_each_cell_once(self):
        raw = {
            "rebound": [0.99, 0.9, 0.93, 0.89, 0.95],
            "starts_below": [0.88, 0.87, 0.85],
            "smooth_only_crossing": [0.92, 0.915, 0.91],
            "1": [0.95, 0.94, 0.80],  # Excluded cycle 12 has no following neighbour.
        }
        cycles = [{"battery_id": bid, "cycle": i, "soh": soh, "soh_smooth": 0.92 - 0.012 * (i - 10)}
                  for bid, values in raw.items() for i, soh in enumerate(values, 10)]
        pipeline = BatteryPipeline(PipelineConfig(threshold=0.9)).load(cycles)
        diagnostics = pipeline.eol_diagnostics()
        self.assertEqual(diagnostics["n_raw_eligible"], 4)
        self.assertEqual(diagnostics["n_raw_crossings"], 1)

    def test_one_finite_model_is_not_evidence_of_agreement(self):
        pipeline = BatteryPipeline().load([{"battery_id": "T", "cycle": i, "soh": 1} for i in range(3)])
        with patch("battery_modeling.pipeline.fit_all_curves", return_value={"linear": SimpleNamespace(eol=12)}):
            self.assertTrue(np.isnan(pipeline.build_metrics()[0]["eol_spread"]))
        self.assertEqual(pipeline.eol_diagnostics()["n_complete_spreads"], 0)

    def test_coverage_pools_observations_instead_of_averaging_cells(self):
        self.assertEqual(_pooled_coverage([{"n": 1, "covered": 0}, {"n": 9, "covered": 9}]), (0.9, 10))
        self.assertTrue(np.isnan(_pooled_coverage([])[0]))

    def test_custom_run_matches_audit_and_shows_all_four_batches(self):
        cycles, summary = make_demo_data(n_full=14, n_test=0)
        for i, row in enumerate(summary):
            row["batch"] = f"B{i % 4}"
        config = PipelineConfig(threshold=0.981, spread_warning=0.02, validation_cut=130,
                                validation_end=165, prediction_windows=(55, 90, 130),
                                permutation_count=5, grid_size=6)
        pipeline = BatteryPipeline(config).load(cycles, summary)
        audit = {r["check"]: r for r in run_adversarial_audit(pipeline)}
        # Exact model agreement and zero error must be plottable.
        pipeline.metrics[0]["eol_spread"] = 0.0
        pipeline.q3["validation"][0]["eol_proxy_mae"] = 0.0
        with tempfile.TemporaryDirectory() as directory:
            output = export_additional_figures(pipeline, directory, data_source="synthetic_demo")
            report = json.loads((output / "FIGURE_CONTRACT_AND_QA.json").read_text(encoding="utf-8"))
            self.assertEqual(report["eol_diagnostics"]["n_raw_crossings"], audit["observed_eol_crossings"]["value"])
            self.assertEqual(report["max_relative_effect_change"], audit["leave_one_batch_lme"]["value"])
            batch = report["batch_stability"]
            self.assertEqual(batch["n_batches"], 4)
            self.assertEqual(batch["completed"] + len(batch["skipped"]), 4)
            if batch["skipped"]:
                self.assertIsNone(report["max_relative_effect_change"])
                self.assertEqual(audit["leave_one_batch_lme"]["status"], "WARN")
            self.assertEqual(report["gpr_coverage"]["coverage"], audit["gpr_95pct_coverage"]["value"])
            self.assertEqual(report["gpr_coverage"]["n"], 14 * 35)
            self.assertEqual(report["gpr_coverage"]["window"], pipeline.q3["selected_window"])
            self.assertEqual(audit["q3_observation_window"]["value"], pipeline.q3["selected_window"])
            self.assertIn("0.981", report["reviewer_risk"])
            self.assertIn("spread>2%", report["reviewer_risk"])
            labels = {svg.name: "".join(ElementTree.parse(svg).getroot().itertext())
                      for svg in Path(directory).glob("*.svg")}
            self.assertEqual(len(labels), 4)
            for label in labels.values():
                self.assertIn("合成数据演示", label)
            self.assertIn("批次 B3", labels["fig_q2_batch_confounding_and_stability.svg"])
            self.assertIn("131–165", labels["fig_q3_prediction_reliability_and_eol_gap.svg"])
