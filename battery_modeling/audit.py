"""Adversarial, conclusion-level audit for the battery modelling pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .cli import add_model_arguments, model_config
from .io import to_float, write_csv
from .models import fit_all_curves, standardise
from .pipeline import BatteryPipeline, _json_safe


def _check(check_id: str, status: str, value: Any, criterion: str, detail: str) -> dict[str, Any]:
    return {"check": check_id, "status": status, "value": value, "criterion": criterion, "detail": detail}


def _gpr_coverage_by_battery(pipeline: BatteryPipeline) -> list[dict[str, Any]]:
    """Fit through the selected Q3 window and assess the exported forecast horizon."""
    window = (pipeline.q3 or pipeline.run_q3())["selected_window"]
    output = []
    common = pipeline.config.q3_validation == "common"
    future, sample = pipeline._validation_sample(window, coverage=True)
    for record, actual in sample:
        x, y = pipeline._window_series(record, window)
        fit = fit_all_curves(x, y, threshold=pipeline.config.threshold).get("gpr")
        if fit is None:
            if common:
                return []
            continue
        mean, std = fit.predict_std(future)
        valid = np.isfinite(actual) & np.isfinite(mean) & np.isfinite(std) & (std >= 0)
        if common and not np.array_equal(valid, np.isfinite(actual)):
            # A partially available interval cannot describe the common sample.
            return []
        count = int(np.sum(valid))
        if count:
            covered = int(np.sum(np.abs(actual[valid] - mean[valid]) <= 1.96 * std[valid]))
            output.append({"battery_id": record.battery_id, "window": window, "n_observations": len(x),
                           "coverage": covered / count, "n": count, "covered": covered})
    return output


def _pooled_coverage(rows: list[dict[str, Any]]) -> tuple[float, int]:
    total = sum(row["n"] for row in rows)
    covered = sum(row["covered"] for row in rows)
    return (covered / total if total else float("nan")), total


def _leave_one_batch(pipeline: BatteryPipeline) -> tuple[float, dict[str, float]]:
    rows = pipeline._q2_rows()
    if len({str(row.get("batch", "unknown")) for row in rows}) < 3:
        return float("nan"), {}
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
    valid_train = bool(train_metrics) and all(row["end_cycle"] >= pipeline.config.validation_end for row in train_metrics)
    checks.append(_check("validation_train_horizon", "PASS" if valid_train else "FAIL",
                         len(train_metrics), f"所有训练电池 ≥ {pipeline.config.validation_end} 循环",
                         "截断验证必须拥有独立的未来真值。"))

    batches = sorted({str(row.get("batch", "unknown")) for row in pipeline.metrics})
    checks.append(_check("batch_alias_and_levels", "PASS" if len(batches) > 1 and "unknown" not in batches else "FAIL",
                         len(batches), "> 1 且无 unknown", f"识别批次：{', '.join(batches)}。"))
    q2_rows = pipeline._q2_rows()
    q2_target = np.array([row["eol_median"] for row in q2_rows])
    first = pipeline._permutation_group_test(q2_rows, q2_target)
    second = pipeline._permutation_group_test(q2_rows, q2_target)
    repeatability = "PASS" if first == second else "FAIL"
    if not np.isfinite(first.get("p_value", np.nan)):
        repeatability = "WARN"
    checks.append(_check("permutation_repeatability", repeatability,
                         first.get("p_value"), "同一输入重复运行完全一致", "使用局部固定随机种子。"))

    window = pipeline.q3["selected_window"]
    skipped = pipeline.q3["n_test_insufficient"]
    validated = pipeline.q3["selection_source"] == "validation"
    incomplete = pipeline.q3["incomplete_candidates"]
    selected = pipeline.q3["selected_validation"]
    scores = (f"选中模型使用 {selected['n_cells']} 块训练电池的 {selected['n_points']} 个真值点。"
              if validated else "无有效验证分数，使用默认回退。")
    checks.append(_check("q3_observation_window", "PASS" if validated and not skipped and not incomplete else "WARN",
                         window, "有验证分数、候选预测完整，且测试电池窗口内均有至少 3 个有效 SOH 观测",
                         f"{pipeline.config.q3_validation_label()}，拟合截止第 {window} 循环。{scores}"
                         f"排除预测不完整的候选共 {incomplete} 个。观测不足而未预测的测试电池共 {skipped} 块。"))

    coverage, n_coverage = _pooled_coverage(_gpr_coverage_by_battery(pipeline))
    coverage_status = "PASS" if 0.85 <= coverage <= 0.99 else "WARN"
    coverage_note = ("过低为欠覆盖，过高为过度保守。" if n_coverage
                     else "没有可评估的区间覆盖率。请核对真值、预测均值和标准差。")
    checks.append(_check("gpr_95pct_coverage", coverage_status, coverage, "0.85–0.99",
                         f"拟合截止第 {window} 循环。第 {pipeline.config.validation_cut + 1}–{pipeline.config.validation_end} 循环共 "
                         f"{n_coverage} 个可评估点。{coverage_note}"))

    max_change, batch_changes = _leave_one_batch(pipeline)
    stability_status = "PASS" if max_change <= 2 else "WARN"
    checks.append(_check("leave_one_batch_lme", stability_status, max_change, "最大相对变化 ≤ 2",
                         "各批次：" + json.dumps(batch_changes, ensure_ascii=False)))

    diagnostics = pipeline.eol_diagnostics()
    high_spread = diagnostics["n_high_spreads"]
    complete = diagnostics["n_complete_spreads"]
    spread_ok = complete == len(pipeline.metrics) and complete > 0 and high_spread / complete <= 0.2
    checks.append(_check("eol_model_spread", "PASS" if spread_ok else "WARN",
                         high_spread, f"三模型均可估计且警示比例 ≤ 20%（阈值 {pipeline.config.spread_warning * 100:g}%）",
                         f"共 {len(pipeline.metrics)} 块，三模型结果完整 {complete} 块，超阈值 {high_spread} 块。"))

    crossings = diagnostics["n_raw_crossings"]
    checks.append(_check("observed_eol_crossings", "PASS" if crossings else "WARN",
                         crossings, f"原始 SOH 从高于 {pipeline.config.threshold:g} 降至阈值或以下的电池数 > 0",
                         f"至少有两次原始观测的电池共 {diagnostics['n_raw_eligible']} 块。"
                         "每块至多计一次，排除插值点。越过阈值不能单独验证绝对寿命。"))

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
    add_model_arguments(parser)
    parser.add_argument("--cycle-train", type=Path, required=True)
    parser.add_argument("--battery-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/audit"))
    parser.add_argument("--permutations", type=int, default=1000)
    args = parser.parse_args(argv)
    config = model_config(args)
    pipeline = BatteryPipeline(config).load(args.cycle_train, args.battery_summary)
    checks = run_adversarial_audit(pipeline)
    write_audit_report(args.output_dir, checks)
    print(json.dumps({row["check"]: row["status"] for row in checks}, ensure_ascii=False, indent=2))
    return 1 if any(row["status"] == "FAIL" for row in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
