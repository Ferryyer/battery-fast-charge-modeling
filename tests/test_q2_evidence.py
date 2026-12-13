"""Q2 requires identifiable effects and an explicit account of every batch."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from battery_modeling import BatteryPipeline, PipelineConfig, audit


def fixture(n=18):
    rng = np.random.default_rng(2812)
    model = BatteryPipeline(PipelineConfig(permutation_count=19))
    model.metrics = [
        {"c1": rng.uniform(3.6, 5.6), "c2": rng.uniform(3.6, 5.9), "q1": rng.uniform(0.19, 0.67),
         "mean_tavg": rng.uniform(22, 35), "batch": f"B{i % 3}", "policy": f"P{i % 4}",
         "eol_median": rng.uniform(230, 610)}
        for i in range(n)
    ]
    return model


class DesignTests(unittest.TestCase):
    def test_a_constant_design_has_no_five_independent_effects(self):
        p = fixture()
        for row in p.metrics:
            row.update(c1=4, q1=0.8, c2=4, mean_tavg=25)
        with patch.object(p, "_random_intercept_lme") as fit:
            result = p.run_q2()
            fit.assert_not_called()
        self.assertEqual(result["status"], "rank_deficient")
        self.assertEqual(result["design"], {"rank": 1, "columns": 6, "residual_df": 17})
        self.assertEqual((result["effects"], result["vif"]), ([], []))
        self.assertTrue(np.isfinite(result["group_test"]["p_value"]))

    def test_small_and_saturated_designs_do_not_report_confidence_intervals(self):
        for n, status in [(4, "rank_deficient"), (6, "no_residual_df")]:
            with self.subTest(n=n):
                p = fixture(n)
                self.assertEqual(p.run_q2()["status"], status)
                self.assertEqual(p.q2["design"]["residual_df"], 0)
                self.assertFalse(p.q2["effects"])
                self.assertIsNone(audit._leave_one_batch(p).maximum)

    def test_roundoff_in_equal_lifetimes_cannot_support_a_policy_fit(self):
        p = fixture()
        for i, row in enumerate(p.metrics):
            row["eol_median"] = 200 + 1e-12 * (i % 3)
        with patch("battery_modeling.pipeline.stats.weibull_min.fit") as fit:
            record = p._weibull_per_policy({"same": p.metrics})[0]
            fit.assert_not_called()
        self.assertEqual(record["fit_status"], "constant_response")
        self.assertNotIn("weibull_shape", record)
        self.assertEqual(p.run_q2()["status"], "constant_response")
        self.assertFalse(p.q2["effects"])
        self.assertFalse(np.isfinite(p.q2["group_test"]["p_value"]))
        self.assertEqual(audit._leave_one_batch(p).status, "constant_response")

    def test_weibull_counts_positive_estimates_and_never_exports_an_invalid_fit(self):
        p = fixture()
        for i, value in enumerate((0, -1, None, np.inf, np.nan)):
            p.metrics[i]["eol_median"] = value
        samples = {"few": p.metrics[:7], "varied": p.metrics}
        first, second = p._weibull_per_policy(samples)
        self.assertEqual((first["n"], first["fit_status"]), (2, "insufficient_samples"))
        self.assertEqual((second["n"], second["fit_status"]), (13, "ok"))
        self.assertGreater(second["weibull_shape"], 0)
        for parameters in ((0, 0, 1), (np.nan, 0, 1), (0.001, 0, 1), (1, 0, np.inf)):
            with self.subTest(parameters=parameters),                  patch("battery_modeling.pipeline.stats.weibull_min.fit", return_value=parameters):
                row = p._weibull_per_policy(samples)[1]
                self.assertEqual(row["fit_status"], "invalid_fit")
                self.assertNotIn("weibull_mean", row)

    def test_single_stage_unused_c2_cannot_generate_variation(self):
        p = fixture()
        p.metrics[0].update(c1=4.1, q1=80, c2=99)
        initial, _ = p._q2_design(p._q2_rows())
        p.metrics[0].update(q1=0.8, c2=None)
        other, _ = p._q2_design(p._q2_rows())
        np.testing.assert_allclose(initial, other)
        np.testing.assert_allclose(initial[0, :4], [4.1, 0.8, 4.1, 4.1])

    def test_lost_temperature_variation_is_reported_even_when_the_other_columns_vary(self):
        p = fixture()
        for row in p.metrics:
            row["mean_tavg"] = None
        result = p.run_q2()
        self.assertEqual(result["status"], "rank_deficient")
        self.assertEqual(result["design"]["rank"], 5)
        self.assertFalse(result["effects"])

    def test_nonconvergence_invalid_uncertainty_and_linear_algebra_failure(self):
        for failure, status in (("convergence", "not_converged"), ("cov", "invalid_fit"),
                                ("singular", "invalid_fit")):
            p = fixture()
            def bad(*args):
                if failure == "singular":
                    raise np.linalg.LinAlgError("fixture")
                answer = BatteryPipeline._random_intercept_lme(*args)
                answer["converged"] = failure != "convergence"
                if failure == "cov":
                    answer["covariance"][2, 2] = np.nan
                return answer

            with self.subTest(failure=failure), patch.object(p, "_random_intercept_lme", side_effect=bad):
                self.assertEqual(p.run_q2()["status"], status)
                self.assertFalse(p.q2["effects"])
                self.assertIsNone(audit._leave_one_batch(p).maximum)

    def test_group_test_requires_labels_that_can_move_within_a_batch(self):
        p = fixture()
        for row in p.metrics:
            row["policy"] = row["batch"]
        test = p.run_q2()["group_test"]
        self.assertFalse(np.isfinite(test["p_value"]))
        self.assertEqual(test["reason"], "no_within_batch_contrast")

    def test_one_batch_uses_the_declared_ols_fallback(self):
        p = fixture()
        for row in p.metrics:
            row["batch"] = "only"
        result = p.run_q2()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["effects"]), 5)
        self.assertIn("OLS", result["lme"]["implementation"])
        self.assertEqual(audit._leave_one_batch(p).status, "insufficient_batches")


class BatchTests(unittest.TestCase):
    def test_all_estimable_subsets_retain_their_worst_change(self):
        p = fixture(36)
        report = audit._leave_one_batch(p)
        self.assertEqual(report.status, "ok")
        self.assertEqual(set(report.changes), {"B0", "B1", "B2"})
        self.assertEqual(report.maximum, max(report.changes.values()))
        self.assertEqual(report.skipped, {})

    def test_a_failed_holdout_cannot_hide_behind_two_successful_fits(self):
        p = fixture()
        for row in p.metrics[:-2]:
            row["batch"] = "dominant"
        report = audit._leave_one_batch(p)
        self.assertEqual(report.status, "incomplete")
        self.assertEqual(set(report.changes), {"B1", "B2"})
        self.assertEqual(report.skipped, {"dominant": "rank_deficient"})
        self.assertIsNone(report.maximum)

    def test_removing_the_only_source_of_temperature_contrast_is_diagnosed(self):
        p = fixture(36)
        for row in p.metrics:
            if row["batch"] != "B2":
                row["mean_tavg"] = 25.0
        report = audit._leave_one_batch(p)
        self.assertEqual(report.skipped, {"B2": "rank_deficient"})
        self.assertIsNone(report.maximum)

    def test_unavailable_audit_values_are_explicit_in_markdown_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            checks = [{"check": "example", "value": value, "status": "WARN",
                       "criterion": "finite", "detail": "test"} for value in (None, float("nan"), np.inf)]
            audit.write_audit_report(tmp, checks)
            md = (Path(tmp) / "ADVERSARIAL_AUDIT.md").read_text(encoding="utf-8")
            self.assertEqual(md.count("不可估计"), 3)
            data = json.loads((Path(tmp) / "adversarial_audit.json").read_text(encoding="utf-8"))
            self.assertEqual([r["value"] for r in data["checks"]], [None, None, None])
