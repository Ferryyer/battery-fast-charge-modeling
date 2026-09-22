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

from .audit import _leave_one_batch
from .figures import ACCENT, METHOD, NEUTRAL, PALE, POLICY_LABELS, SIGNAL, _panel, _policy_label
from .io import write_csv
from .models import fit_all_curves
from .pipeline import BatteryPipeline, PipelineConfig


figure_width_mm = 183


def _style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "legend.fontsize": 6.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.unicode_minus": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def _save(fig: plt.Figure, directory: Path, stem: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{stem}.svg")
    fig.savefig(directory / f"{stem}.pdf")
    fig.savefig(directory / f"{stem}.png", dpi=300)
    fig.savefig(directory / f"{stem}.tiff", dpi=600)
    plt.close(fig)


def _plain_log_ticks(ax: plt.Axes, axis: str) -> None:
    """Use editable ASCII labels and avoid missing Unicode-minus glyphs in log ticks."""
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


def _figure_eol_robustness(pipeline: BatteryPipeline, directory: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2047, 3.20), gridspec_kw={"width_ratios": [1, 1.05, 1]})
    metrics = pipeline.metrics
    spread = np.sort(np.array([row["eol_spread"] for row in metrics if np.isfinite(row["eol_spread"])]))
    if np.any(spread <= 0):
        raise ValueError("EoL spread must be strictly positive before logarithmic plotting")
    ax = axes[0]
    ax.step(spread, np.arange(1, len(spread) + 1) / len(spread), where="post", color=SIGNAL, lw=1.4)
    ax.axvline(pipeline.config.spread_warning, color=ACCENT, ls="--", lw=0.9)
    n_warn = int(np.sum(spread > pipeline.config.spread_warning))
    ax.text(pipeline.config.spread_warning * 1.15, 0.18, f"{n_warn}/{len(spread)} 超阈值", color=ACCENT, fontsize=6.5)
    ax.set_xscale("log")
    _plain_log_ticks(ax, "x")
    ax.set(xlabel="三模型 EoL spread（对数坐标）", ylabel="累计电池比例", title="外推模型分歧的总体分布")
    _panel(ax, "a")

    ax = axes[1]
    linear = np.array([row["eol_linear"] for row in metrics], dtype=float)
    power = np.array([row["eol_power"] for row in metrics], dtype=float)
    gpr = np.array([row["eol_gpr"] for row in metrics], dtype=float)
    valid = np.isfinite(linear) & np.isfinite(power) & np.isfinite(gpr) & (linear > 0) & (power > 0) & (gpr > 0)
    ax.scatter(linear[valid], power[valid] / linear[valid], color=ACCENT, marker="s", s=14, alpha=0.7, label="幂律 / 线性")
    ax.scatter(linear[valid], gpr[valid] / linear[valid], color=SIGNAL, marker="^", s=14, alpha=0.7, label="GPR / 线性")
    ax.axhline(1, color="#222222", ls="--", lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    _plain_log_ticks(ax, "x")
    _plain_log_ticks(ax, "y")
    ax.set(xlabel="线性模型 EoL（循环）", ylabel="相对线性模型的 EoL 比值", title="模型差异来自外推形状而非拟合误差")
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
    if len(order):
        top = order[0]
        ax.annotate(f"电池 {sensitivity[top]['battery_id']}\n{values[top]:+.0f}%", (0, values[top]),
                    xytext=(8, -4), textcoords="offset points", fontsize=6.5, color=ACCENT, va="top")
    ax.set(xlabel="电池（按 |变化| 排序）", ylabel="SOH≤1 后的 EoL 变化（%）", title="SOH 口径风险集中于单个异常电池")
    ax.set_xticks([])
    _panel(ax, "c")
    fig.suptitle("Q1 稳健性｜观测窗不足使 EoL 高度依赖外推模型与异常口径", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, directory, "fig_q1_robustness_and_model_disagreement")


def _figure_batch_structure(pipeline: BatteryPipeline, directory: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2047, 3.25), gridspec_kw={"width_ratios": [0.9, 1.4, 0.8]})
    policies = _policy_order(pipeline)
    batches = sorted({str(row["batch"]) for row in pipeline.metrics})
    matrix = np.zeros((len(policies), len(batches)), dtype=int)
    for row in pipeline.metrics:
        if row["policy"] in policies and str(row["batch"]) in batches:
            matrix[policies.index(row["policy"]), batches.index(str(row["batch"]))] += 1
    ax = axes[0]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("counts", ["#F4F7F8", PALE, SIGNAL])
    image = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=max(int(matrix.max()), 1))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j]:
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "#222222", fontsize=6)
    ax.set_xticks(range(len(batches)), [f"批次 {batch}" for batch in batches])
    ax.set_yticks(range(len(policies)), [_policy_label(policy) for policy in policies])
    ax.set_title("策略—批次样本结构")
    _panel(ax, "a")

    ax = axes[1]
    markers = ("o", "s", "^")
    colors = ("#677381", SIGNAL, ACCENT)
    for batch, marker, color in zip(batches, markers, colors):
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
    ax.set_yscale("log")
    _plain_log_ticks(ax, "y")
    ax.set_xticks(range(len(policies)), [_policy_label(policy) for policy in policies], rotation=34, ha="right")
    ax.set(ylabel="三模型中位 EoL（循环，对数坐标）", title="策略寿命分布受批次构成制约")
    handles = [plt.Line2D([0], [0], marker=marker, color="none", markerfacecolor=color,
                          markeredgecolor=color, label=f"批次 {batch}")
               for batch, marker, color in zip(batches, markers, colors)]
    ax.legend(handles=handles, ncol=3, loc="upper left")
    _panel(ax, "b")

    ax = axes[2]
    _, changes = _leave_one_batch(pipeline)
    names = sorted(changes)
    values = [changes[name] for name in names]
    bar_colors = [ACCENT if value > 2 else SIGNAL for value in values]
    ax.bar(range(len(names)), values, color=bar_colors, width=0.62)
    ax.axhline(2, color="#222222", ls="--", lw=0.8)
    for index, value in enumerate(values):
        ax.text(index, value + 0.08, f"{value:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(names)), [f"去掉批次 {name}" for name in names], rotation=28, ha="right")
    ax.set(ylabel="固定效应最大相对变化", title="留一批次敏感性")
    _panel(ax, "c")
    fig.suptitle("Q2 识别风险｜策略与批次嵌套，参数效应依赖最大批次", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, directory, "fig_q2_batch_confounding_and_stability")


def _gpr_coverage_by_battery(pipeline: BatteryPipeline) -> list[dict[str, float | str]]:
    output = []
    for metric in pipeline.metrics:
        if metric["is_test"] or metric["end_cycle"] < pipeline.config.validation_end:
            continue
        record = pipeline.records[str(metric["battery_id"])]
        column = pipeline._soh_column(record.rows)
        train = [row for row in record.rows if row["cycle"] <= pipeline.config.validation_cut]
        x = np.array([row["cycle"] for row in train], dtype=float)
        y = np.array([row[column] for row in train], dtype=float)
        fit = fit_all_curves(x, y).get("gpr")
        if fit is None:
            continue
        future = np.arange(pipeline.config.validation_cut + 1, pipeline.config.validation_end + 1)
        mean, std = fit.predict_std(future)
        truth = {int(row["cycle"]): row[column] for row in record.rows}
        actual = np.array([truth.get(int(cycle), np.nan) for cycle in future])
        valid = np.isfinite(actual) & np.isfinite(mean) & np.isfinite(std)
        coverage = float(np.mean(np.abs(actual[valid] - mean[valid]) <= 1.96 * std[valid]))
        output.append({"battery_id": metric["battery_id"], "coverage": coverage, "n": int(np.sum(valid))})
    return output


def _figure_prediction_validation(pipeline: BatteryPipeline, directory: Path) -> list[dict[str, float | str]]:
    fig, axes = plt.subplots(2, 2, figsize=(7.2047, 5.15))
    rows = pipeline.q3["validation"]
    for ax, metric, label, title in (
        (axes[0, 0], "rmse", "RMSE（SOH）", "轨迹误差随观测窗缩小"),
        (axes[0, 1], "r2", "决定系数 $R^2$", "解释度随观测窗提高"),
    ):
        for method, (name, color, marker) in METHOD.items():
            selected = sorted([row for row in rows if row["method"] == method], key=lambda row: row["window"])
            ax.plot([row["window"] for row in selected], [row[metric] for row in selected],
                    color=color, marker=marker, lw=1.2, ms=3.4, label=name)
        ax.set(xlabel="早期观测窗 N（循环）", ylabel=label, title=title)
    axes[0, 0].legend(ncol=3)
    _panel(axes[0, 0], "a")
    _panel(axes[0, 1], "b")

    ax = axes[1, 0]
    eol_values = np.array([row["eol_proxy_mae"] for row in rows], dtype=float)
    if np.any(eol_values[np.isfinite(eol_values)] <= 0):
        raise ValueError("EoL proxy errors must be strictly positive before logarithmic plotting")
    for method, (name, color, marker) in METHOD.items():
        selected = sorted([row for row in rows if row["method"] == method], key=lambda row: row["window"])
        ax.plot([row["window"] for row in selected], [row["eol_proxy_mae"] for row in selected],
                color=color, marker=marker, lw=1.2, ms=3.4, label=name)
    ax.set_yscale("log")
    _plain_log_ticks(ax, "y")
    ax.set(xlabel="早期观测窗 N（循环）", ylabel="EoL 代理 MAE（循环，对数坐标）",
           title="轨迹准确不等于寿命外推可靠")
    _panel(ax, "c")

    coverage = _gpr_coverage_by_battery(pipeline)
    ax = axes[1, 1]
    ordered = sorted(coverage, key=lambda row: row["coverage"])
    values = np.array([row["coverage"] for row in ordered])
    ax.scatter(np.arange(len(values)), values, color=SIGNAL, s=12)
    ax.axhline(0.95, color="#222222", ls="--", lw=0.8, label="标称 95%")
    ax.axhline(float(np.mean(values)), color=ACCENT, lw=1, label=f"总体 {np.mean(values):.3f}")
    ax.set(xlabel="非测试电池（按覆盖率排序）", ylabel="151–200 循环覆盖率", title="GPR 95% 区间的逐电池校准")
    ax.set_ylim(-0.03, 1.04)
    ax.legend(loc="lower right")
    _panel(ax, "d")
    fig.suptitle("Q3 验证逻辑｜短期轨迹预测可信，但长期 EoL 外推仍不稳定", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, directory, "fig_q3_prediction_reliability_and_eol_gap")
    return coverage


def _figure_q4_decision_logic(pipeline: BatteryPipeline, directory: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2047, 3.25), gridspec_kw={"width_ratios": [0.9, 1.1, 1.15]})
    ax = axes[0]
    sobol = pipeline.run_sobol_sensitivity(256)
    names = ["C1", "Q1", "C2"]
    first = [row["first_order"] for row in sobol]
    total = [row["total"] for row in sobol]
    x = np.arange(3)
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
    ax.set(xlabel="第一阶段倍率 C1", ylabel="第二阶段倍率 C2", title="推荐点位于观测策略可行域")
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
    ax.axvline(pipeline.q4["cv_offset_min"], color="#222222", ls="--", lw=0.8, label="全局中位校准")
    ax.set_yticks(range(len(policies)), [_policy_label(policy) for policy in policies])
    ax.set(xlabel="实测时间减去 CC 解析时间（min）", title="CC-CV 校准偏移\n并非各策略一致")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _position: f"{value:g}"))
    ax.legend(loc="lower right")
    ax.text(-0.18, 1.08, "c", transform=ax.transAxes, fontweight="bold", fontsize=8,
            ha="left", va="bottom")
    fig.suptitle("Q4 决策逻辑｜C2 主导代理寿命，推荐点受可行域和时间校准共同约束", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, directory, "fig_q4_sensitivity_feasibility_and_calibration")


def export_additional_figures(pipeline: BatteryPipeline, directory: str | Path) -> Path:
    """Export four additional robustness-led figure sets and their source data."""
    _style()
    if not pipeline.q4:
        pipeline.run_all()
    target = Path(directory)
    _figure_eol_robustness(pipeline, target)
    _figure_batch_structure(pipeline, target)
    coverage = _figure_prediction_validation(pipeline, target)
    _figure_q4_decision_logic(pipeline, target)
    write_csv(target / "source_gpr_coverage_by_battery.csv", coverage)
    _, changes = _leave_one_batch(pipeline)
    write_csv(target / "source_leave_one_batch_lme.csv",
              [{"excluded_batch": batch, "max_relative_effect_change": value} for batch, value in changes.items()])
    contract = {
        "archetype": "quantitative grid",
        "backend": "Python/matplotlib",
        "final_width_mm": 183,
        "source_observations": {"batteries": len(pipeline.metrics), "cycles": len(pipeline.cycles)},
        "figures": {
            "fig_q1_robustness_and_model_disagreement": "EoL 高度依赖外推模型，SOH 口径风险集中于电池 1。",
            "fig_q2_batch_confounding_and_stability": "策略与批次嵌套使固定效应对最大批次敏感。",
            "fig_q3_prediction_reliability_and_eol_gap": "短期轨迹预测准确不等于长期 EoL 可靠。",
            "fig_q4_sensitivity_feasibility_and_calibration": "C2 主导寿命代理，推荐受可行域和校准共同约束。",
        },
        "statistics": "LME 为批次随机截距；GPR 区间为均值±1.96σ；Sobol 使用 Jansen 估计。",
        "exclusions": "仅在具体数值不可用时跳过该标记；未抽样、未删减电池或循环以改善外观。",
        "reviewer_risk": "无真实 SOH=0.80 交叉；46/49 块三模型 spread>20%；留一批次最大变化>4倍。",
    }
    (target / "FIGURE_CONTRACT_AND_QA.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate additional Chinese Nature-style battery figures.")
    parser.add_argument("--cycle-train", type=Path, required=True)
    parser.add_argument("--battery-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    pipeline = BatteryPipeline(PipelineConfig(permutation_count=1000)).load(args.cycle_train, args.battery_summary)
    pipeline.run_all()
    export_additional_figures(pipeline, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
