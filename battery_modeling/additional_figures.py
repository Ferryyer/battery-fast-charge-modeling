"""Additional Chinese Nature-style figures focused on robustness and logic."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .audit import BatchStability, _gpr_coverage_by_battery, _leave_one_batch, _pooled_coverage
from .figures import ACCENT, METHOD, NEUTRAL, PALE, SIGNAL, _panel, _policy_label, _stamp
from .figures import _style as _base_style
from .cli import add_model_arguments, model_config
from .io import write_csv
from .pipeline import BatteryPipeline, Q2_REASONS, _json_safe


figure_width_mm = 183


def _style() -> str:
    family = _base_style()
    mpl.rcParams.update({
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "legend.fontsize": 6.2,
    })
    return family


def _save(fig: plt.Figure, directory: Path, stem: str, data_source: str) -> None:
    _stamp(fig, data_source)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{stem}.svg")
    fig.savefig(directory / f"{stem}.pdf")
    fig.savefig(directory / f"{stem}.png", dpi=300)
    fig.savefig(directory / f"{stem}.tiff", dpi=600)
    plt.close(fig)


def _scale_wide_range(ax: plt.Axes, axis: str) -> None:
    """Keep linear ticks for zeros and narrow ranges with no labelled log decade."""
    lo, hi = ax.dataLim.intervalx if axis == "x" else ax.dataLim.intervaly
    if not (0 < lo and 100 * lo <= hi):
        return
    if axis == "x":
        ax.set_xscale("log")
    else:
        ax.set_yscale("log")

    def formatter(value: float, _position: float) -> str:
        if not np.isfinite(value) or value == 0:
            return "0" if value == 0 else ""
        exponent = int(np.floor(np.log10(abs(value))))
        if exponent <= -3 or exponent >= 4:
            return f"{value:.0e}".replace("e+", "e")
        return f"{value:g}"

    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(mticker.FuncFormatter(formatter))
    target.set_minor_formatter(mticker.NullFormatter())


def _policy_order(pipeline: BatteryPipeline) -> list[str]:
    return [row["policy"] for row in sorted(pipeline.q1["policy_summary"], key=lambda row: row["eol_median"])]


def _figure_eol_robustness(pipeline: BatteryPipeline, directory: Path, data_source: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2047, 3.20), gridspec_kw={"width_ratios": [1, 1.05, 1]})
    metrics = pipeline.metrics
    spread = np.sort(np.array([row["eol_spread"] for row in metrics if np.isfinite(row["eol_spread"])]))
    ax = axes[0]
    if len(spread):
        ax.step(spread, np.arange(1, len(spread) + 1) / len(spread), where="post", color=SIGNAL, lw=1.4)
    n_warn = int(np.sum(spread > pipeline.config.spread_warning))
    label = f"{n_warn}/{len(spread)} 超阈值" if len(spread) else "三模型结果不完整"
    ax.axvline(pipeline.config.spread_warning, color=ACCENT, ls="--", lw=0.9, label=label)
    _scale_wide_range(ax, "x")
    ax.legend(loc="best")
    ax.set(xlabel="三模型 EoL spread", ylabel="累计电池比例", title="三模型分歧的总体分布")
    _panel(ax, "a")

    ax = axes[1]
    linear = np.array([row.get("eol_linear", np.nan) for row in metrics], dtype=float)
    power = np.array([row.get("eol_power", np.nan) for row in metrics], dtype=float)
    gpr = np.array([row.get("eol_gpr", np.nan) for row in metrics], dtype=float)
    valid = np.isfinite(linear) & np.isfinite(power) & np.isfinite(gpr) & (linear > 0) & (power > 0) & (gpr > 0)
    ax.scatter(linear[valid], power[valid] / linear[valid], color=ACCENT, marker="s", s=14, alpha=0.7, label="幂律 / 线性")
    ax.scatter(linear[valid], gpr[valid] / linear[valid], color=SIGNAL, marker="^", s=14, alpha=0.7, label="GPR / 线性")
    ax.axhline(1, color="#222222", ls="--", lw=0.7)
    _scale_wide_range(ax, "x")
    _scale_wide_range(ax, "y")
    ax.set(xlabel="线性模型 EoL（循环）", ylabel="相对线性模型的 EoL 比值", title="幂律与 GPR 相对线性模型的比值")
    ax.legend(loc="lower right")
    _panel(ax, "b")

    ax = axes[2]
    sensitivity = pipeline.sensitivity_soh_truncation()
    values = np.array([row["delta_pct"] for row in sensitivity], dtype=float)
    order = np.argsort(np.nan_to_num(np.abs(values), nan=-1))[::-1]
    colors = [ACCENT if abs(values[index]) > 5 else "#B9C0C7" for index in order]
    ax.bar(np.arange(len(order)), values[order], width=0.75, color=colors)
    ax.axhline(5, color="#555555", ls=":", lw=0.7)
    ax.axhline(-5, color="#555555", ls=":", lw=0.7)
    if len(order) and np.isfinite(values[order[0]]):
        top = order[0]
        ax.annotate(f"电池 {sensitivity[top]['battery_id']}\n{values[top]:+.0f}%", (0, values[top]),
                    xytext=(8, -4), textcoords="offset points", fontsize=6.5, color=ACCENT, va="top")
    ax.set(xlabel="电池（按 |变化| 排序）", ylabel="SOH≤1 后的 EoL 变化（%）", title="截断 SOH 对模型 EoL 的影响")
    ax.set_xticks([])
    _panel(ax, "c")
    fig.suptitle("Q1 稳健性｜模型分歧与 SOH 截断敏感性", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    _save(fig, directory, "fig_q1_robustness_and_model_disagreement", data_source)


def _figure_batch_structure(pipeline: BatteryPipeline, directory: Path, data_source: str,
                            stability: BatchStability) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2047, 3.25), gridspec_kw={"width_ratios": [0.9, 1.4, 0.8]})
    policies = _policy_order(pipeline)
    batches = sorted({str(row["batch"]) for row in pipeline.metrics})
    matrix = np.zeros((len(policies), len(batches)), dtype=int)
    for row in pipeline.metrics:
        if row["policy"] in policies and str(row["batch"]) in batches:
            matrix[policies.index(row["policy"]), batches.index(str(row["batch"]))] += 1
    ax = axes[0]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("counts", ["#F4F7F8", PALE, SIGNAL])
    ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=max(int(matrix.max()), 1))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j]:
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "#222222", fontsize=6)
    ax.set_xticks(range(len(batches)), batches, rotation=30 if len(batches) > 3 else 0)
    ax.set_xlabel("批次")
    ax.set_yticks(range(len(policies)), [_policy_label(policy) for policy in policies])
    ax.set_title("策略—批次样本结构")
    _panel(ax, "a")

    ax = axes[1]
    markers = ("o", "s", "^", "D", "v")
    colors = ("#677381", SIGNAL, ACCENT)
    styles = [(batch, markers[i % len(markers)], colors[i % len(colors)]) for i, batch in enumerate(batches)]
    for batch, marker, color in styles:
        for i, policy in enumerate(policies):
            values = [row["eol_median"] for row in pipeline.metrics
                      if row["policy"] == policy and str(row["batch"]) == batch and np.isfinite(row["eol_median"])]
            if values:
                jitter = np.linspace(-0.055, 0.055, len(values)) if len(values) > 1 else np.array([0.0])
                ax.scatter(i + jitter, values, s=16, marker=marker, color=color, alpha=0.78,
                           label=f"批次 {batch}" if i == 0 else None)
    all_eol = np.array([row["eol_median"] for row in pipeline.metrics], dtype=float)
    if np.any(all_eol[np.isfinite(all_eol)] <= 0):
        raise ValueError("EoL must be strictly positive before logarithmic plotting")
    _scale_wide_range(ax, "y")
    ax.margins(y=0.22)
    ax.set_xticks(range(len(policies)), [_policy_label(policy) for policy in policies], rotation=34, ha="right")
    ax.set(ylabel="模型中位 EoL（循环）", title="各批次的策略寿命分布")
    handles = [plt.Line2D([0], [0], marker=marker, color="none", markerfacecolor=color,
                          markeredgecolor=color, label=f"批次 {batch}")
               for batch, marker, color in styles]
    ax.legend(handles=handles, ncol=min(3, len(batches)), loc="best")
    _panel(ax, "b")

    ax = axes[2]
    names = sorted(stability.changes)
    values = [stability.changes[name] for name in names]
    bar_colors = [ACCENT if value > 2 else SIGNAL for value in values]
    ax.bar(range(len(names)), values, color=bar_colors, width=0.62)
    ax.axhline(2, color="#222222", ls="--", lw=0.8)
    for index, value in enumerate(values):
        ax.text(index, value + 0.08, f"{value:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(names)), names, rotation=28, ha="right")
    ax.set_xlabel("排除的批次")
    ax.set(ylabel="固定效应最大相对变化", title="留一批次敏感性")
    if not names:
        ax.clear()
        ax.set_axis_off()
        ax.set_title("留一批次不可估计")
        ax.text(0.5, 0.5, Q2_REASONS[stability.status], ha="center", transform=ax.transAxes)
    elif stability.skipped:
        ax.set_title(f"仅完成 {len(names)}/{stability.n_batches} 个批次")
    if names:
        ax.margins(y=0.16)
    _panel(ax, "c")
    fig.suptitle("Q2 批次诊断｜样本构成与留一批次固定效应变化", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    _save(fig, directory, "fig_q2_batch_confounding_and_stability", data_source)


def _figure_prediction_validation(pipeline: BatteryPipeline, directory: Path, data_source: str) -> list[dict[str, float | str]]:
    fig, axes = plt.subplots(2, 2, figsize=(7.2047, 5.15))
    rows = pipeline.q3["validation"]
    for ax, metric, label, title in (
        (axes[0, 0], "rmse", "RMSE（SOH）", "不同观测窗的轨迹误差"),
        (axes[0, 1], "r2", "决定系数 $R^2$", "不同观测窗的决定系数"),
    ):
        for method, (name, color, marker) in METHOD.items():
            selected = sorted([row for row in rows if row["method"] == method], key=lambda row: row["window"])
            ax.plot([row["window"] for row in selected], [row[metric] for row in selected],
                    color=color, marker=marker, lw=1.2, ms=3.4, label=name)
        ax.set(xlabel="拟合截止循环 N", ylabel=label, title=title)
    axes[0, 0].legend(ncol=3)
    _panel(axes[0, 0], "a")
    _panel(axes[0, 1], "b")

    ax = axes[1, 0]
    for method, (name, color, marker) in METHOD.items():
        selected = sorted([row for row in rows if row["method"] == method], key=lambda row: row["window"])
        ax.plot([row["window"] for row in selected], [row["eol_proxy_mae"] for row in selected],
                color=color, marker=marker, lw=1.2, ms=3.4, label=name)
    _scale_wide_range(ax, "y")
    ax.set(xlabel="拟合截止循环 N", ylabel="EoL 代理 MAE（循环）",
           title="相对完整轨迹 GPR 的 EoL 误差")
    _panel(ax, "c")

    cutoffs = sorted({row["window"] for row in rows})
    for panel in (axes[0, 0], axes[0, 1], axes[1, 0]):
        if not cutoffs:
            panel.text(0.5, 0.5, "无有效验证点", transform=panel.transAxes, ha="center")
        elif len(cutoffs) <= 8:
            panel.set_xticks(cutoffs)
    coverage = _gpr_coverage_by_battery(pipeline)
    ax = axes[1, 1]
    ordered = sorted(coverage, key=lambda row: row["coverage"])
    values = np.array([row["coverage"] for row in ordered])
    ax.scatter(np.arange(len(values)), values, color=SIGNAL, s=12)
    ax.axhline(0.95, color="#222222", ls="--", lw=0.8, label="标称 95%")
    pooled, count = _pooled_coverage(coverage)
    if count:
        ax.axhline(pooled, color=ACCENT, lw=1, label=f"按观测点 {pooled:.3f}")
    else:
        ax.text(0.5, 0.5, "区间覆盖率不可估计", transform=ax.transAxes, ha="center")
    horizon = f"{pipeline.config.validation_cut + 1}–{pipeline.config.validation_end}"
    ax.set(xlabel="非测试电池（按覆盖率排序）", ylabel=f"{horizon} 循环覆盖率", title=f"GPR 95% 区间校准（N={pipeline.q3['selected_window']}）")
    ax.set_ylim(-0.03, 1.04)
    ax.legend(loc="lower right")
    _panel(ax, "d")
    fig.suptitle(f"Q3 {pipeline.config.q3_validation_label()}｜轨迹误差、EoL 代理与区间覆盖率", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    _save(fig, directory, "fig_q3_prediction_reliability_and_eol_gap", data_source)
    return coverage


def _figure_q4_decision_logic(pipeline: BatteryPipeline, directory: Path, data_source: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2047, 3.25), gridspec_kw={"width_ratios": [0.9, 1.1, 1.15]})
    ax = axes[0]
    sobol = pipeline.run_sobol_sensitivity(256)
    names = [row["parameter"].replace("Q1_fraction", "Q1") for row in sobol]
    if not sobol:
        ax.text(0.5, 0.5, "不可估计", transform=ax.transAxes, ha="center")
    first = [row["first_order"] for row in sobol]
    total = [row["total"] for row in sobol]
    x = np.arange(len(names))
    width = 0.34
    ax.bar(x - width / 2, first, width, color=PALE, edgecolor=SIGNAL, label="一阶 S1")
    ax.bar(x + width / 2, total, width, color=SIGNAL, label="总效应 ST")
    ax.set_xticks(x, names)
    ax.set(ylabel="Sobol 指数", title="寿命代理的全局敏感性")
    ax.legend()
    ax.text(-0.24, 1.08, "a", transform=ax.transAxes, fontweight="bold", fontsize=8,
            ha="left", va="bottom")

    ax = axes[1]
    observed = pipeline._strategy_points()
    pareto = pipeline.q4["pareto"]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("soc", ["#DCE9EC", SIGNAL])
    if observed:
        ax.scatter([row["c1"] for row in observed], [row["c2"] for row in observed], marker="D", s=28,
                   facecolor="white", edgecolor=NEUTRAL, linewidth=0.8, label="已观测策略", zorder=3)
    scatter = ax.scatter([row["c1"] for row in pareto], [row["c2"] for row in pareto],
                         c=[row["q1"] for row in pareto], cmap=cmap, vmin=0.19, vmax=0.8,
                         s=22, edgecolor="white", linewidth=0.3, label="Pareto 候选")
    rec = pipeline.q4["recommendation"]
    if rec:
        ax.scatter(rec["c1"], rec["c2"], marker="*", s=100, color=ACCENT, edgecolor="#222222",
                   linewidth=0.5, label="折中推荐", zorder=5)
    ax.set(xlabel="第一阶段倍率 C1", ylabel="第二阶段倍率 C2", title="观测策略与 Pareto 候选")
    fig.colorbar(scatter, ax=ax, fraction=0.045, pad=0.03, label="切换 SOC Q1")
    ax.legend(loc="upper right")
    ax.text(-0.18, 1.08, "b", transform=ax.transAxes, fontweight="bold", fontsize=8,
            ha="left", va="bottom")

    ax = axes[2]
    residuals = defaultdict(list)
    for metric in pipeline.metrics:
        strategy = pipeline._normalise_strategy(metric["c1"], metric["q1"], metric["c2"])
        if strategy is None or not np.isfinite(metric["mean_chargetime"]):
            continue
        point = dict(zip(("c1", "q1", "c2"), strategy))
        residuals[metric["policy"]].append(metric["mean_chargetime"] - pipeline._time_model(point, 0))
    policies = sorted(residuals, key=lambda policy: np.median(residuals[policy]))
    centers = [float(np.median(residuals[policy])) for policy in policies]
    ax.barh(range(len(policies)), centers, color=[ACCENT if abs(value) > 0.5 else SIGNAL for value in centers], height=0.62)
    if residuals:
        ax.axvline(pipeline.q4["cv_offset_min"], color="#222222", ls="--", lw=0.8, label="全局中位校准")
        ax.margins(y=0.14)
        ax.legend(loc="lower right")
    ax.set_yticks(range(len(policies)), [_policy_label(policy) for policy in policies])
    ax.set(xlabel="实测时间减去 CC 解析时间（min）", title="各策略的 CC-CV 校准偏移")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _position: f"{value:g}"))
    ax.text(-0.18, 1.08, "c", transform=ax.transAxes, fontweight="bold", fontsize=8,
            ha="left", va="bottom")
    fig.suptitle("Q4 决策逻辑｜代理寿命敏感性、策略候选与时间校准", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    _save(fig, directory, "fig_q4_sensitivity_feasibility_and_calibration", data_source)


@mpl.rc_context()
def export_additional_figures(pipeline: BatteryPipeline, directory: str | Path,
                              data_source: str = "user_provided") -> Path:
    """Export four additional robustness-led figure sets and their source data."""
    family = _style()
    if not pipeline.q4:
        pipeline.run_all()
    target = Path(directory)
    stability = _leave_one_batch(pipeline)
    max_change = stability.maximum
    _figure_eol_robustness(pipeline, target, data_source)
    _figure_batch_structure(pipeline, target, data_source, stability)
    coverage = _figure_prediction_validation(pipeline, target, data_source)
    _figure_q4_decision_logic(pipeline, target, data_source)
    write_csv(target / "source_gpr_coverage_by_battery.csv", coverage)
    write_csv(target / "source_leave_one_batch_lme.csv",
              [{"excluded_batch": batch, "max_relative_effect_change": stability.changes.get(batch),
                "status": stability.skipped.get(batch, "ok")}
               for batch in sorted(stability.changes.keys() | stability.skipped.keys())])
    diag = pipeline.eol_diagnostics()
    pooled, count = _pooled_coverage(coverage)
    change_label = f"{max_change:.3g}" if max_change is not None else "不可估计"
    contract = {
        "data_source": data_source,
        "eol_diagnostics": diag,
        "max_relative_effect_change": max_change,
        "batch_stability": {"status": stability.status, "n_batches": stability.n_batches,
                            "completed": len(stability.changes), "skipped": stability.skipped},
        "q3_validation": pipeline.config.q3_validation,
        "gpr_coverage": {"window": pipeline.q3["selected_window"], "n": count, "coverage": pooled},
        "archetype": "quantitative grid",
        "backend": "Python/matplotlib",
        "font_family": family,
        "final_width_mm": 183,
        "source_observations": {"batteries": len(pipeline.metrics), "cycles": len(pipeline.cycles)},
        "figures": {
            "fig_q1_robustness_and_model_disagreement": "三模型分歧和截断 SOH 后的 EoL 变化。",
            "fig_q2_batch_confounding_and_stability": "各批次样本构成和留一批次固定效应变化。",
            "fig_q3_prediction_reliability_and_eol_gap": f"{pipeline.config.q3_validation_label()}的轨迹误差、EoL 代理误差和预测区间覆盖率。",
            "fig_q4_sensitivity_feasibility_and_calibration": "代理寿命的 Sobol 指数、Pareto 候选与时间校准。",
        },
        "statistics": "Q2 多批次采用随机截距，单批次采用 OLS。GPR 区间为均值±1.96σ。Sobol 使用 Jansen 估计。",
        "exclusions": "原始 SOH 排除插值点，每块至少两个有效观测。三模型分歧仅统计三者 EoL 均有效的电池。"
                      "区间覆盖率按非测试电池的有效验证点汇总。每次排除后至少保留两个批次，设计满秩且剩余自由度为正。仅汇总所有排除均成功的结果。",
        "reviewer_risk": (
            f"原始 SOH 向下越过 {diag['threshold']:g} 的电池 {diag['n_raw_crossings']}/{diag['n_raw_eligible']} 块。"
            f"三模型 spread>{diag['spread_warning'] * 100:g}% 的电池 "
            f"{diag['n_high_spreads']}/{diag['n_complete_spreads']} 块。"
            f"留一批次最大相对变化 {change_label}。这些诊断不能单独验证绝对寿命。"
        ),
    }
    (target / "FIGURE_CONTRACT_AND_QA.json").write_text(
        json.dumps(_json_safe(contract), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate additional Chinese Nature-style battery figures.")
    add_model_arguments(parser)
    parser.add_argument("--cycle-train", type=Path, required=True)
    parser.add_argument("--battery-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    pipeline = BatteryPipeline(model_config(args)).load(args.cycle_train, args.battery_summary)
    pipeline.run_all()
    export_additional_figures(pipeline, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
