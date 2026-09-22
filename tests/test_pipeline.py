from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from battery_modeling.demo import make_demo_data
from battery_modeling.pipeline import BatteryPipeline, PipelineConfig


class PipelineSmokeTest(unittest.TestCase):
    def test_all_questions_and_exports(self):
        cycles, summary = make_demo_data()
        pipeline = BatteryPipeline(PipelineConfig(permutation_count=20, grid_size=7)).load(cycles, summary)
        result = pipeline.run_all()
        self.assertEqual(len(result["q1"]["policy_summary"]), 9)
        self.assertEqual(result["q2"]["status"], "ok")
        self.assertTrue(result["q3"]["validation"])
        self.assertIn(result["q3"]["selected_method"], {"linear", "power", "gpr"})
        self.assertEqual(result["q4"]["status"], "ok")
        with tempfile.TemporaryDirectory() as directory:
            output = pipeline.export(Path(directory))
            self.assertTrue((output / "q1_battery_metrics.csv").exists())
            self.assertTrue((output / "q1_weibull.csv").exists())
            self.assertTrue((output / "q3_test_predictions.csv").exists())
            self.assertTrue((output / "q4_sobol.csv").exists())
            self.assertTrue((output / "q4_recommendation.json").exists())
            self.assertTrue((output / "figures" / "fig_q4_calibration_and_pareto.svg").exists())
            self.assertTrue((output / "figures" / "QA_NOTES.md").exists())

    def test_official_cycle_12_interpolation_and_ir_zero(self):
        cycles, summary = make_demo_data(n_full=2, n_test=0)
        target = next(row for row in cycles if row["battery_id"] == "1" and row["cycle"] == 12)
        target["soh"] = 1.5
        cycles[0]["ir"] = 0
        pipeline = BatteryPipeline().load(cycles, summary)
        row = next(row for row in pipeline.records["1"].rows if row["cycle"] == 1)
        self.assertTrue(row["ir_zero_to_nan"])
        row_11 = next(row for row in pipeline.records["1"].rows if row["cycle"] == 11)
        row_12 = next(row for row in pipeline.records["1"].rows if row["cycle"] == 12)
        row_13 = next(row for row in pipeline.records["1"].rows if row["cycle"] == 13)
        self.assertAlmostEqual(row_12["soh"], (row_11["soh"] + row_13["soh"]) / 2)
        self.assertTrue(row_12["official_cycle_12_interpolated"])


if __name__ == "__main__":
    unittest.main()
