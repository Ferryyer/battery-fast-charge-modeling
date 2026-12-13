"""Chinese, publication-oriented figures for the Q1-Q4 result chain."""

from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

from .pipeline import Q2_REASONS


METHOD = {"linear": ("线性", "#5B6573", "o"),
          "power": ("幂律", "#C15F3C", "s"),
          "gpr": ("GPR", "#357A8A", "^")}
SIGNAL = "#357A8A"
ACCENT = "#C15F3C"
NEUTRAL = "#6B7280"
PALE = "#DCE9EC"
figure_width_mm = 183

POLICY_LABELS = {
    "3_6C-80PER_3_6C": "3.6C–80%（双段）",
    "80PER_3_6C": "3.6C–80%（单段）",
    "4_8C_80PER_4_8C": "4.8C–80%（旧结构）",
    "3_7C_31PER_5_9C_NEWSTRUCTURE": "3.7C–31%–5.9C",
    "4_8C_80PER_4_8C_NEWSTRUCTURE": "4.8C–80%（新结构）",
    "5C_67PER_4C_NEWSTRUCTURE": "5.0C–67%–4.0C",
    "5_3C_54PER_4C_NEWSTRUCTURE": "5.3C–54%–4.0C",
    "5_6C_19PER_4_6C_NEWSTRUCTURE": "5.6C–19%–4.6C",
    "5_6C_36PER_4_3C_NEWSTRUCTURE": "5.6C–36%–4.3C",
}


def _policy_label(policy: str) -> str:
    return POLICY_LABELS.get(str(policy), str(policy))


_CJK_FAMILIES = (
    "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "SimHei",
    "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
    "Source Han Sans CN", "WenQuanYi Micro Hei",
    "Noto Sans CJK JP", "Arial Unicode MS",
)


def _figure_font() -> str:
    """Pick a local font that can render the labels and the demo notice."""
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    for family in _CJK_FAMILIES:
        if family not in installed:
            continue
        try:
            props = font_manager.FontProperties(family=family)
            path = font_manager.findfont(props, fallback_to_default=False)
            font = font_manager.get_font(path)
        except (OSError, RuntimeError, ValueError):
            continue
        if all(font.get_char_index(ord(char)) for char in "电池寿命合成数据演示｜不可作为竞赛结论"):
            return family
    warnings.warn(
        "No supported CJK font found. Chinese labels and the synthetic demo notice "
        "may be unreadable. Install Noto Sans CJK SC or WenQuanYi Micro Hei and rerun.",
        UserWarning,
        stacklevel=2,
    )
    return "DejaVu Sans"


def _style() -> str:
    family = _figure_font()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.unicode_minus": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    return family


def _panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.13, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=8,
            ha="left", va="bottom")


def _stamp(fig: plt.Figure, data_source: str) -> None:
    if data_source == "synthetic_demo":
        fig.text(0.995, 0.006, "合成数据演示｜不可作为竞赛结论", ha="right", va="bottom",
                 fontsize=6.5, color="#A63D40", fontweight="bold")


def _save(fig: plt.Figure, directory: Path, stem: str, data_source: str) -> None:
    _stamp(fig, data_source)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def _q1(pipeline: Any, directory: Path, data_source: str) -> None:
    all_eol = np.array([row.get("eol_median", np.nan) for row in pipeline.metrics], dtype=float)
    if np.any(all_eol[np.isfinite(all_eol)] <= 0):
        raise ValueError("EoL must be strictly positive before using a logarithmic axis")
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 82 / 25.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for record in pipeline.records.values():
        column = pipeline._soh_column(record.rows)
        x = np.array([float(row["cycle"]) for row in record.rows])
        y = np.array([float(row[column]) for row in record.rows])
        ax.plot(x, y, color="#AEB4BA", lw=0.45, alpha=0.5, rasterized=True)
    summaries = pipeline.q1["policy_summary"]
    valid = [row for row in summaries if np.isfinite(row["eol_median"])]
    highlight = []
    if valid:
        highlight = [min(valid, key=lambda row: row["eol_median"]), max(valid, key=lambda row: row["eol_median"])]
    for summary, color, label in zip(highlight, (ACCENT, SIGNAL), ("相对短寿命代表", "相对长寿命代表")):
        record = pipeline.records[str(summary["representative_battery"])]
        column = pipeline._soh_column(record.rows)
        x = np.array([float(row["cycle"]) for row in record.rows])
        y = np.array([float(row[column]) for row in record.rows])
        ax.plot(x, y, color=color, lw=1.4, label=label)
    ax.axhline(pipeline.config.threshold, color="#222222", ls="--", lw=0.8, label=f"EoL 阈值（SOH={pipeline.config.threshold:g}）")
    ax.set(xlabel="循环次数", ylabel="健康状态 SOH", title="观测轨迹与寿命阈值")
    ax.legend(loc="lower left")
    _panel(ax, "a")

    ax = axes[1]
    metrics = pipeline.metrics
    policies = [row["policy"] for row in sorted(valid, key=lambda row: row["eol_median"])]
    for index, policy in enumerate(policies):
        rows = [row for row in metrics if row["policy"] == policy]
        for offset, (method, (name, color, marker)) in zip((-0.16, 0, 0.16), METHOD.items()):
            values = np.array([row.get(f"eol_{method}", np.nan) for row in rows], dtype=float)
            values = values[np.isfinite(values) & (values > 0)]
            if len(values):
                center = float(np.median(values))
                lo, hi = np.percentile(values, [25, 75]) if len(values) > 1 else (center, center)
                ax.errorbar(index + offset, center, yerr=[[center - lo], [hi - center]], fmt=marker,
                            color=color, ms=3.2, capsize=2, lw=0.8, label=name if index == 0 else None)
    if policies:
        ax.set_yscale("log")
        ax.legend(ncol=3, loc="upper left")
    ax.set_xticks(range(len(policies)))
    ax.set_xticklabels([_policy_label(policy) for policy in policies], rotation=32, ha="right")
    ax.set(ylabel="模型 EoL（循环）", title="策略寿命的模型敏感性")
    _panel(ax, "b")
    diag = pipeline.eol_diagnostics()
    fig.suptitle(f"Q1｜原始 SOH 向下越过阈值的电池数 {diag['n_raw_crossings']}/{diag['n_raw_eligible']}"
                 "（排除插值点）与模型 EoL", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, directory, "fig_q1_soh_and_eol", data_source)


def _q2(pipeline: Any, directory: Path, data_source: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 78 / 25.4), gridspec_kw={"width_ratios": [1.35, 1]})
    labels = {"C1": "第一阶段倍率 C1", "Q1_fraction": "切换 SOC Q1", "C2": "第二阶段倍率 C2",
              "C_avg": "平均倍率 Cavg", "Tavg": "平均温度 Tavg"}
    effects = pipeline.q2.get("effects", [])
    y = np.arange(len(effects))[::-1]
    ax = axes[0]
    for yi, row in zip(y, effects):
        coef, lo, hi = row["coefficient_per_1sd"], row["ci_low"], row["ci_high"]
        significant = row.get("bh_fdr_q", 1) < 0.05
        color = ACCENT if significant else NEUTRAL
        ax.errorbar(coef, yi, xerr=[[coef - lo], [hi - coef]], fmt="o", ms=4, capsize=2.5, color=color, lw=1)
        ax.text(hi, yi + 0.18, f"q={row.get('bh_fdr_q', np.nan):.3f}", color=color, fontsize=6, ha="right")
    ax.axvline(0, color="#222222", ls="--", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([labels.get(row["feature"], row["feature"]) for row in effects])
    estimator = pipeline.q2.get("lme", {}).get("implementation", "")
    label = "单一批次 OLS" if "OLS" in estimator else "批次随机截距 LME"
    ax.set(xlabel="标准化固定效应（EoL 循环数 / 1 SD）", title=f"{label} 固定效应与 95% CI")
    if not effects:
        ax.clear()
        ax.set_axis_off()
        ax.set_title("固定效应不可估计")
        ax.text(0.5, 0.54, Q2_REASONS[pipeline.q2["status"]], ha="center", transform=ax.transAxes)
        design = pipeline.q2.get("design")
        if design:
            ax.text(0.5, 0.4, f"秩 {design['rank']}/{design['columns']}，剩余自由度 {design['residual_df']}",
                    ha="center", transform=ax.transAxes)
    _panel(ax, "a")

    ax = axes[1]
    vif = pipeline.q2.get("vif", [])
    names = [labels.get(row["feature"], row["feature"]) for row in vif]
    values = [row["vif"] for row in vif]
    colors = [ACCENT if value > 10 else SIGNAL for value in values]
    bars = ax.barh(np.arange(len(values))[::-1], values, color=colors, height=0.62)
    ax.axvline(10, color="#222222", ls="--", lw=0.7)
    ax.set_yticks(np.arange(len(values))[::-1])
    ax.set_yticklabels(names)
    ax.set(xlabel="方差膨胀因子 VIF", title="共线性诊断")
    for bar, value in zip(bars, values):
        ax.text(value, bar.get_y() + bar.get_height() / 2, f" {value:.1f}", va="center", fontsize=6)
    if not vif:
        ax.clear()
        ax.set_axis_off()
        ax.set_title("共线性诊断")
        ax.text(0.5, 0.5, "未报告 VIF", ha="center", transform=ax.transAxes)
    _panel(ax, "b")
    test = pipeline.q2.get("group_test", {})
    p_value = test.get("p_value", np.nan)
    test_label = f"批次内置换检验 p={p_value:.4f}" if np.isfinite(p_value) else "置换检验不可估计"
    fig.suptitle(f"Q2｜模型效应与共线性（{test_label}）", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, directory, "fig_q2_lme_and_vif", data_source)


def _q3(pipeline: Any, directory: Path, data_source: str) -> None:
    observations = {str(m["battery_id"]): pipeline.records[str(m["battery_id"])]
                    for m in pipeline.metrics if m["is_test"]}
    ids = sorted(observations, key=lambda bid: (0, int(bid)) if bid.isdecimal() else (1, bid))
    n_rows = (min(len(ids), 9) + 2) // 3
    fig = plt.figure(figsize=(183 / 25.4, (58 + 40 * n_rows) / 25.4))
    grid = fig.add_gridspec(1 + n_rows, 3, height_ratios=[1.05] + [1] * n_rows,
                            hspace=0.72, wspace=0.30, top=1 - 0.48 / fig.get_figheight())
    ax = fig.add_subplot(grid[0, :])
    rows = pipeline.q3.get("validation", [])
    for method, (name, color, marker) in METHOD.items():
        selected = sorted([row for row in rows if row["method"] == method], key=lambda row: row["window"])
        if selected:
            ax.plot([row["window"] for row in selected], [row["rmse"] for row in selected],
                    color=color, marker=marker, ms=3.5, lw=1.2, label=name)
    ax.set(xlabel="拟合截止循环 N", ylabel="SOH 预测 RMSE",
           title=pipeline.config.q3_validation_label())
    if rows:
        cutoffs = sorted({row["window"] for row in rows})
        if len(cutoffs) <= 8:
            ax.set_xticks(cutoffs)
        ax.legend(ncol=3)
    else:
        ax.text(0.5, 0.5, "无有效验证点", transform=ax.transAxes, ha="center")
    _panel(ax, "a")

    predictions = defaultdict(list)
    chosen = pipeline.q3.get("selected_method", "gpr")
    window = pipeline.q3["selected_window"]
    for row in pipeline.q3.get("test_predictions", []):
        if row["method"] == chosen:
            predictions[str(row["battery_id"])].append(row)
    for panel_index, battery_id in enumerate(ids[:9]):
        record = observations[battery_id]
        ax = fig.add_subplot(grid[1 + panel_index // 3, panel_index % 3])
        x, y = pipeline._window_series(record, window)
        gaps = np.flatnonzero(np.diff(x) > 1) + 1
        ax.plot(np.insert(x, gaps, np.nan), np.insert(y, gaps, np.nan), color="#2B2B2B", lw=0.9,
                marker="." if len(gaps) or len(x) < 3 else None, ms=2, label="窗口内观测")
        pred = sorted(predictions[battery_id], key=lambda row: row["cycle"])
        if pred:
            px = np.array([row["cycle"] for row in pred])
            py = np.array([row["soh_pred"] for row in pred])
            ax.plot(px, py, color=METHOD[chosen][1], lw=1.1, marker="." if len(px) == 1 else None,
                    label=f"{METHOD[chosen][0]} 预测")
            sd = np.array([row.get("soh_pred_sd", np.nan) for row in pred])
            if np.any(np.isfinite(sd)):
                ax.fill_between(px, py - 1.96 * sd, py + 1.96 * sd, color=PALE, lw=0)
        else:
            ax.text(0.5, 0.5, "窗口内观测不足", transform=ax.transAxes, ha="center")
        ax.axvline(window, color="#9CA3AF", ls=":", lw=0.6)
        ax.set_title(f"电池 {battery_id}", fontsize=7)
        if panel_index + 3 >= min(len(ids), 9):
            ax.set_xlabel("循环次数")
        if panel_index % 3 == 0:
            ax.set_ylabel("SOH")
        if panel_index == 0:
            ax.legend(loc="best", fontsize=5.5)
        _panel(ax, chr(ord("b") + panel_index))
    selection = "共同验证选择" if pipeline.config.q3_validation == "common" else "截断验证选择"
    if not rows:
        selection = "无有效验证，默认使用"
    horizon = f"{pipeline.config.validation_cut + 1}–{pipeline.config.validation_end}"
    forecast = f"测试电池第 {horizon} 循环预测" if predictions else "无可用测试预测"
    if len(ids) > 9:
        forecast += f"（展示前 9/{len(ids)} 块）"
    fig.suptitle(f"Q3｜{selection} {METHOD[chosen][0]}（N={window}），{forecast}", fontsize=9, fontweight="bold", y=0.995)
    _save(fig, directory, "fig_q3_truncated_validation", data_source)


def _q4(pipeline: Any, directory: Path, data_source: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 82 / 25.4))
    ax = axes[0]
    analytic, observed = [], []
    for row in pipeline.metrics:
        if not np.isfinite(row.get("mean_chargetime", np.nan)):
            continue
        strategy = pipeline._normalise_strategy(row["c1"], row["q1"], row["c2"])
        if strategy is None:
            continue
        point = dict(zip(("c1", "q1", "c2"), strategy))
        analytic.append(pipeline._time_model(point, 0))
        observed.append(row["mean_chargetime"])
    ax.scatter(analytic, observed, s=13, color=SIGNAL, alpha=0.75, edgecolor="white", linewidth=0.3)
    if analytic:
        lo, hi = min(analytic + observed), max(analytic + observed)
        ax.plot([lo, hi], [lo, hi], color="#222222", ls="--", lw=0.7, label="未校准 y=x")
        offset = pipeline.q4.get("cv_offset_min", 0)
        ax.plot([lo, hi], [lo + offset, hi + offset], color=ACCENT, lw=1, label=f"校准偏移={offset:.2f} min")
        ax.legend()
    ax.set(xlabel="CC 解析充电时间（min）", ylabel="实测充电时间（min）", title="充电时间校准")
    _panel(ax, "a")

    ax = axes[1]
    by_policy = defaultdict(list)
    for row in pipeline.metrics:
        if np.isfinite(row.get("eol_median", np.nan)):
            by_policy[str(row["policy"])].append(row)
    observed_time, observed_life = [], []
    for rows in by_policy.values():
        values_time = [row["mean_chargetime"] for row in rows if np.isfinite(row.get("mean_chargetime", np.nan))]
        values_life = [row["eol_median"] for row in rows if np.isfinite(row.get("eol_median", np.nan))]
        if values_time and values_life:
            observed_time.append(float(np.median(values_time)))
            observed_life.append(float(np.median(values_life)))
    if observed_time:
        ax.scatter(observed_time, observed_life, marker="D", s=18, facecolor="white", edgecolor=NEUTRAL,
                   linewidth=0.7, label="已观测策略", zorder=4)
    pareto = pipeline.q4.get("pareto", [])
    if pareto:
        x = np.array([row["charge_time_min"] for row in pareto])
        y = np.array([row["predicted_eol"] for row in pareto])
        order = np.argsort(x)
        ax.plot(x[order], y[order], color=SIGNAL, lw=1.2)
        ax.scatter(x, y, s=12, color=SIGNAL, label="Pareto 前沿")
    rec = pipeline.q4.get("recommendation")
    if rec:
        ax.scatter(rec["charge_time_min"], rec["predicted_eol"], marker="*", s=100,
                   color=ACCENT, edgecolor="#222222", linewidth=0.5, zorder=5,
                   label=f"折中推荐 C1={rec['c1']:.2f}C\nQ1={rec['q1']:.0%}  C2={rec['c2']:.2f}C")
    ax.set(xlabel="校准充电时间（min）", ylabel="代理模型预测 EoL（循环）", title="快充—寿命 Pareto 前沿")
    if observed_time or pareto or rec:
        ax.legend(loc="best")
    _panel(ax, "b")
    fig.suptitle("Q4｜充电时间校准与代理寿命权衡", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, directory, "fig_q4_calibration_and_pareto", data_source)


@mpl.rc_context()
def export_nature_figures(pipeline: Any, directory: str | Path, data_source: str = "user_provided") -> Path:
    """Export four source-traceable Chinese figure sets as SVG/PDF/PNG/TIFF."""
    family = _style()
    target = Path(directory)
    _q1(pipeline, target, data_source)
    _q2(pipeline, target, data_source)
    _q3(pipeline, target, data_source)
    _q4(pipeline, target, data_source)
    notes = (
        "# 图件 QA 说明\n\n"
        f"- 数据来源标记：{data_source}\n"
        "- 图型：定量网格；Q1–Q4 各图均有主证据与验证/诊断证据。\n"
        f"- 最终宽度：183 mm（双栏）；绘图字体：{family}。\n"
        "- 导出：可编辑 SVG/PDF，300 dpi PNG，600 dpi TIFF。\n"
        f"- Q2 状态 {pipeline.q2['status']}。固定效应区间采用正态近似，单批次采用 OLS。\n"
        "- GPR 阴影为均值 ±1.96 个预测标准差。\n"
        "- 完整定量源数据位于上一级输出目录的 CSV/JSON 文件。\n"
        f"- 模型 EoL 使用 SOH={pipeline.config.threshold:g}。原始 SOH 越过阈值不能单独验证绝对寿命。\n"
        f"- Q3 {pipeline.config.q3_validation_label()}，拟合截止第 {pipeline.q3['selected_window']} 循环。窗口内有效观测不足的测试电池共 "
        f"{pipeline.q3['n_test_insufficient']} 块。\n"
        "- Q3 以完整轨迹的 GPR 拟合值计算 EoL 代理误差。Q4 使用代理寿命。\n"
    )
    (target / "QA_NOTES.md").write_text(notes, encoding="utf-8")
    return target
