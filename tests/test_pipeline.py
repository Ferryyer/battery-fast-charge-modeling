from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl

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
            original_fonts = list(mpl.rcParams["font.sans-serif"])
            output = pipeline.export(Path(directory), data_source="synthetic_demo")
            self.assertEqual(mpl.rcParams["font.sans-serif"], original_fonts)
            self.assertTrue((output / "q1_battery_metrics.csv").exists())
            self.assertTrue((output / "q1_weibull.csv").exists())
            self.assertTrue((output / "q3_test_predictions.csv").exists())
            self.assertTrue((output / "q4_sobol.csv").exists())
            self.assertTrue((output / "q4_recommendation.json").exists())
            self.assertTrue((output / "figures" / "fig_q4_calibration_and_pareto.svg").exists())
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["q2"]["design"], {"rank": 6, "columns": 6, "residual_df": 43})
            self.assertEqual(manifest["q2"]["implementation"], "random-intercept ML/GLS")
            self.assertEqual(manifest["q3"]["selection_source"], "validation")
            self.assertEqual(manifest["q3"]["n_test_predicted"], 9)
            self.assertEqual(manifest["q3"]["n_test_insufficient"], 0)
            cutoff = manifest["q3"]["selected_window"]
            self.assertTrue(all(r["window"] == cutoff for r in result["q3"]["test_predictions"]))
            diagnostics = manifest["q1"]["eol_diagnostics"]
            self.assertEqual(diagnostics["n_raw_crossings"], 0)
            self.assertEqual(diagnostics["n_complete_spreads"], 49)
            self.assertEqual(diagnostics["n_high_spreads"], 2)
            figures = output / "figures"
            self.assertIn("绘图字体", (figures / "QA_NOTES.md").read_text(encoding="utf-8"))
            svgs = list(figures.glob("*.svg"))
            self.assertEqual(len(svgs), 4)
            for svg in svgs:
                labels = "".join(ET.parse(svg).getroot().itertext())
                self.assertIn("合成数据演示｜不可作为竞赛结论", labels, svg.name)
                if "q3" in svg.name:
                    self.assertIn(f"N={cutoff}", labels)
                    self.assertIn("151–200", labels)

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
