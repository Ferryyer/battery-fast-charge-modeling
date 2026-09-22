"""Adversarial, conclusion-level audit for the battery modelling pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .io import to_float, write_csv
from .models import fit_all_curves, standardise
from .pipeline import BatteryPipeline, PipelineConfig, _json_safe


def _check(check_id: str, status: str, value: Any, criterion: str, detail: str) -> dict[str, Any]:
    return {"check": check_id, "status": status, "value": value, "criterion": criterion, "detail": detail}


def _gpr_coverage(pipeline: BatteryPipeline) -> tuple[float, int]:
    covered, total = 0, 0
    for metric in pipeline.metrics:
        if metric["is_test"] or metric["end_cycle"] < pipeline.config.validation_end:
            continue
        record = pipeline.records[str(metric["battery_id"])]
        column = pipeline._soh_column(record.rows)
        train = [row for row in record.rows if to_float(row["cycle"]) <= pipeline.config.validation_cut]
        x = np.array([to_float(row["cycle"]) for row in train])
        y = np.array([to_float(row[column]) for row in train])
        fit = fit_all_curves(x, y).get("gpr")
        if fit is None:
            continue
        truth = {int(to_float(row["cycle"])): to_float(row[column]) for row in record.rows}
        future = np.arange(pipeline.config.validation_cut + 1, pipeline.config.validation_end + 1)
        mean, std = fit.predict_std(future)
        actual = np.array([truth.get(int(cycle), np.nan) for cycle in future])
        valid = np.isfinite(actual) & np.isfinite(mean) & np.isfinite(std)
        covered += int(np.sum(np.abs(actual[valid] - mean[valid]) <= 1.96 * std[valid]))
        total += int(np.sum(valid))
    return (covered / total if total else float("nan")), total


def _leave_one_batch(pipeline: BatteryPipeline) -> tuple[float, dict[str, float]]:
    rows = [row for row in pipeline.metrics if np.isfinite(to_float(row.get("eol_median")))]
    X, _ = pipeline._q2_design(rows)
    Xs, _, _ = standardise(X)
    design = np.column_stack([np.ones(len(rows)), Xs])
    y = np.array([to_float(row["eol_median"]) for row in rows])
    batches = np.array([str(row.get("batch", "unknown")) for row in rows])
    baseline = pipeline._random_intercept_lme(design, y, batches)["beta"]
    changes = {}
    for batch in sorted(set(batches)):
        keep = batches != batch
        if np.sum(keep) <= design.shape[1] or len(set(batches[keep])) < 2:
            continue
        beta = pipeline._random_intercept_lme(design[keep], y[keep], batches[keep])["beta"]
        relative = np.abs(beta[1:] - baseline[1:]) / np.maximum(np.abs(baseline[1:]), 1e-6)
        changes[batch] = float(np.max(relative))
    return (max(changes.values()) if changes else float("nan")), changes


def run_adversarial_audit(pipeline: BatteryPipeline) -> list[dict[str, Any]]:
    """Attack leakage, stability, calibration and extrapolation assumptions."""
    pipeline.run_all()
    checks = []
    test_metrics = [row for row in pipeline.metrics if row["is_test"]]
    train_metrics = [row for row in pipeline.metrics if not row["is_test"]]
    future_test_rows = sum(
        to_float(row["cycle"]) > pipeline.config.validation_cut
        for metric in test_metrics
        for row in pipeline.records[str(metric["battery_id"])].rows
    )
    checks.append(_check("leakage_test_future_rows", "PASS" if future_test_rows == 0 else "FAIL",
                         int(future_test_rows), "= 0", "测试电池不得含截断点后的观测。"))
    valid_train = all(row["end_cycle"] >= pipeline.config.validation_end for row in train_metrics)
    checks.append(_check("validation_train_horizon", "PASS" if valid_train else "FAIL",
                         len(train_metrics), f"所有训练电池 ≥ {pipeline.config.validation_end} 循环",
                         "截断验证必须拥有独立的未来真值。"))

    batches = sorted({str(row.get("batch", "unknown")) for row in pipeline.metrics})
    checks.append(_check("batch_alias_and_levels", "PASS" if len(batches) > 1 and "unknown" not in batches else "FAIL",
                         len(batches), "> 1 且无 unknown", f"识别批次：{', '.join(batches)}。"))
    q2_rows = [row for row in pipeline.metrics if np.isfinite(to_float(row.get("eol_median")))]
    q2_target = np.array([row["eol_median"] for row in q2_rows])
    first = pipeline._permutation_group_test(q2_rows, q2_target)
    second = pipeline._permutation_group_test(q2_rows, q2_target)
    checks.append(_check("permutation_repeatability", "PASS" if first == second else "FAIL",
                         first.get("p_value"), "同一输入重复运行完全一致", "使用局部固定随机种子。"))

    coverage, n_coverage = _gpr_coverage(pipeline)
    coverage_status = "PASS" if 0.85 <= coverage <= 0.99 else "WARN"
    checks.append(_check("gpr_95pct_coverage", coverage_status, coverage, "0.85–0.99",
                         f"基于 {n_coverage} 个 151–200 循环真值点；过低为欠覆盖，过高为过度保守。"))

    max_change, batch_changes = _leave_one_batch(pipeline)
    stability_status = "PASS" if max_change <= 2 else "WARN"
    checks.append(_check("leave_one_batch_lme", stability_status, max_change, "最大相对变化 ≤ 2",
                         "各批次：" + json.dumps(batch_changes, ensure_ascii=False)))

    finite_spread = [row["eol_spread"] for row in pipeline.metrics if np.isfinite(row["eol_spread"])]
    high_spread = sum(value > pipeline.config.spread_warning for value in finite_spread)
    checks.append(_check("eol_model_spread", "PASS" if high_spread / max(len(finite_spread), 1) <= 0.2 else "WARN",
                         high_spread, f"警示电池占比 ≤ 20%（阈值 {pipeline.config.spread_warning:.0%}）",
                         f"{high_spread}/{len(finite_spread)} 块电池超过三模型 spread 阈值。"))

    observed_crossings = sum(row["end_soh"] <= pipeline.config.threshold for row in pipeline.metrics)
    checks.append(_check("observed_eol_crossings", "PASS" if observed_crossings else "WARN",
                         observed_crossings, "> 0 才能验证绝对 EoL",
                         "若为 0，EoL 只能作为相对排序和代理量。"))

    truncation = pipeline.sensitivity_soh_truncation()
    large_shift = [row for row in truncation if np.isfinite(row["delta_pct"]) and abs(row["delta_pct"]) > 5]
    checks.append(_check("soh_cap_sensitivity", "PASS" if len(large_shift) <= 0.2 * len(truncation) else "WARN",
                         len(large_shift), "|ΔEoL|>5% 的电池占比 ≤ 20%",
                         "敏感电池：" + ", ".join(str(row["battery_id"]) for row in large_shift)))

    sobol_256 = pipeline.run_sobol_sensitivity(256)
    sobol_512 = pipeline.run_sobol_sensitivity(512)
    rank_256 = [row["parameter"] for row in sorted(sobol_256, key=lambda row: row["total"], reverse=True)]
    rank_512 = [row["parameter"] for row in sorted(sobol_512, key=lambda row: row["total"], reverse=True)]
    sobol_delta = max((abs(a["total"] - b["total"]) for a, b in zip(sobol_256, sobol_512)), default=float("nan"))
    sobol_ok = rank_256 == rank_512 and sobol_delta <= 0.1
    checks.append(_check("sobol_convergence", "PASS" if sobol_ok else "WARN", sobol_delta,
                         "N=256/512 排序一致且最大 |ΔST|≤0.1", f"排序：{rank_256} / {rank_512}。"))

    rec = pipeline.q4.get("recommendation")
    points = np.array([[row["c1"], row["q1"], row["c2"]] for row in pipeline._strategy_points()])
    rec_inside = bool(rec and len(points) and pipeline._inside_convex_hull(
        np.array([rec["c1"], rec["q1"], rec["c2"]]), points))
    checks.append(_check("q4_recommendation_feasible", "PASS" if rec_inside else "FAIL",
                         rec.get("mahalanobis_distance") if rec else None, "推荐点位于观测策略凸包内",
                         "同时报告马氏距离，避免无约束外推。"))
    return checks


def write_audit_report(output_dir: str | Path, checks: list[dict[str, Any]]) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "adversarial_audit.csv", checks)
    payload = {"summary": {status: sum(row["status"] == status for row in checks)
                           for status in ("PASS", "WARN", "FAIL")}, "checks": checks}
    (output / "adversarial_audit.json").write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = ["# 对抗性检验报告", "", "| 检查 | 状态 | 数值 | 判据 |", "|---|---:|---:|---|"]
    for row in checks:
        value = row["value"]
        shown = f"{value:.6g}" if isinstance(value, float) else str(value)
        lines.append(f"| {row['check']} | {row['status']} | {shown} | {row['criterion']} |")
    lines.extend(["", "## 解释", ""])
    lines.extend(f"- **{row['check']} ({row['status']})**：{row['detail']}" for row in checks)
    (output / "ADVERSARIAL_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run adversarial checks against Q1-Q4 conclusions.")
    parser.add_argument("--cycle-train", type=Path, required=True)
    parser.add_argument("--battery-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/audit"))
    parser.add_argument("--permutations", type=int, default=1000)
    args = parser.parse_args(argv)
    pipeline = BatteryPipeline(PipelineConfig(permutation_count=max(1, args.permutations))).load(
        args.cycle_train, args.battery_summary
    )
    checks = run_adversarial_audit(pipeline)
    write_audit_report(args.output_dir, checks)
    print(json.dumps({row["check"]: row["status"] for row in checks}, ensure_ascii=False, indent=2))
    return 1 if any(row["status"] == "FAIL" for row in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
