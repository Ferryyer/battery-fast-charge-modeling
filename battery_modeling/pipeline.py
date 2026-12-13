"""End-to-end Q1-Q4 battery fast-charge modeling pipeline.

The pipeline consumes two canonical tables:

* ``cycle_train``: one row per battery/cycle, including SOH and optional IR,
  Tavg, and chargetime.
* ``battery_summary``: one row per battery, including policy, batch, C1/Q1/C2
  and an optional ``is_test`` flag.

The implementation deliberately keeps the numerical core dependency-light so
that every result can be rerun without pandas, scikit-learn, or statsmodels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from .io import canonicalise_row, read_table, to_float, write_csv
from .models import CurveFit, elastic_net_coordinate_descent, fit_all_curves, ridge_fit, standardise


def soh_threshold(value: float | str) -> float:
    threshold = float(value)
    if not 0 < threshold <= 1:
        raise ValueError("EoL threshold must be an SOH fraction in (0, 1]")
    return threshold


@dataclass
class PipelineConfig:
    threshold: float = 0.8
    validation_cut: int = 150
    validation_end: int = 200
    prediction_windows: tuple[int, ...] = (50, 100, 125, 150)
    q1_grid: tuple[float, ...] = (19, 31, 36, 54, 67, 80)
    c1_bounds: tuple[float, float] = (3.6, 5.6)
    c2_bounds: tuple[float, float] = (3.6, 5.9)
    grid_size: int = 21
    permutation_count: int = 1000
    random_seed: int = 20260904
    spread_warning: float = 0.20
    q3_validation: str = "per-window"

    def __post_init__(self) -> None:
        self.threshold = soh_threshold(self.threshold)
        if self.q3_validation not in ("per-window", "common"):
            raise ValueError("q3_validation must be 'per-window' or 'common'")
        limits = (self.validation_cut, self.validation_end, *self.prediction_windows)
        if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0 for n in limits):
            raise ValueError("Q3 cycle cutoffs must be positive integers")
        if self.validation_end <= self.validation_cut:
            raise ValueError("validation_end must be greater than validation_cut")

    def q3_validation_label(self) -> str:
        if self.q3_validation == "common":
            return f"共同验证（第 {self.validation_cut + 1} 至 {self.validation_end} 循环）"
        return f"截断验证（第 N+1 至 {self.validation_end} 循环）"


@dataclass
class BatteryRecord:
    battery_id: str
    rows: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)


def _sort_key(row: dict[str, Any]) -> float:
    value = to_float(row.get("cycle"))
    return value if np.isfinite(value) else float("inf")


def _num(row: dict[str, Any], key: str) -> float:
    return to_float(row.get(key))


def _median_or_nan(values: Iterable[float]) -> float:
    values = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    return float(np.median(values)) if len(values) else float("nan")


def _eol_summary(fits: dict[str, CurveFit]) -> tuple[float, float]:
    """Compute spread only if all three fits have finite lifetime estimates."""
    values = [fit.eol for fit in fits.values() if np.isfinite(fit.eol)]
    median = float(np.median(values)) if values else float("nan")
    spread = float(np.ptp(values) / median) if len(values) == 3 and median > 0 else float("nan")
    return median, spread


def _linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 2:
        return float("nan")
    return float(np.polyfit(x[valid], y[valid], 1)[0])


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-14 else float("nan")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _constant_lifetimes(values: np.ndarray) -> bool:
    """Ignore relative differences at 1e-12 from extrapolating numerically identical curves."""
    return bool(np.ptp(values) <= 1e-12 * np.max(np.abs(values)))


Q2_REASONS = {
    "insufficient_strategy_covariates": "可用策略样本不足",
    "rank_deficient": "固定效应设计矩阵不满秩",
    "no_residual_df": "没有剩余自由度",
    "constant_response": "模型寿命没有变化",
    "not_converged": "拟合未收敛",
    "invalid_fit": "拟合或不确定度无效",
    "unknown_batch": "缺少批次信息",
    "insufficient_batches": "可用批次不足三个",
    "incomplete": "部分批次排除后无法估计",
}


class BatteryPipeline:
    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self._clear_data()

    def _clear_data(self) -> None:
        self.rng = np.random.default_rng(self.config.random_seed)
        self._life_surrogate = None
        self._skipped_rows = 0
        self._unused_summary_rows = 0
        self.cycles: list[dict[str, Any]] = []
        self.summary: list[dict[str, Any]] = []
        self.records: dict[str, BatteryRecord] = {}
        self.metrics: list[dict[str, Any]] = []
        self.curve_fits: dict[str, dict[str, CurveFit]] = {}
        self.q1: dict[str, Any] = {}
        self.q2: dict[str, Any] = {}
        self.q3: dict[str, Any] = {}
        self.q4: dict[str, Any] = {}

    def load(self, cycle_train: str | Path | list[dict[str, Any]],
             battery_summary: str | Path | list[dict[str, Any]] | None = None) -> "BatteryPipeline":
        """Replace the current dataset. Failed loads leave no fitted or partial data."""
        self._clear_data()
        try:
            self.cycles = (read_table(cycle_train) if isinstance(cycle_train, (str, Path))
                           else [canonicalise_row(r) for r in cycle_train])
            if battery_summary is not None:
                self.summary = (read_table(battery_summary) if isinstance(battery_summary, (str, Path))
                                else [canonicalise_row(r) for r in battery_summary])
            supplied_ids = [meta.get("battery_id") for meta in self.summary]
            self._merge_metadata()
            self._preprocess()
            self._validate_input()
            self._unused_summary_rows = sum(bid not in self.records for bid in supplied_ids)
        except Exception:
            self._clear_data()
            raise
        return self

    def _validate_input(self) -> None:
        if not self.records:
            raise ValueError("cycle_train contains no rows with battery_id and numeric cycle")
        duplicates = []
        no_soh = []
        leaking_test = []
        for battery_id, record in self.records.items():
            cycles = [row["cycle"] for row in record.rows]
            if any(not cycle.is_integer() for cycle in cycles):
                raise ValueError(f"cycle numbers must be integers for battery {battery_id}")
            if len(cycles) != len(set(cycles)):
                duplicates.append(battery_id)
            column = self._soh_column(record.rows)
            observed = [row["cycle"] for row in record.rows if np.isfinite(row[column])]
            if len(observed) < 3:
                no_soh.append(battery_id)
                continue
            # A single resolved label drives validation, metrics and trajectory export.
            record.metadata["split_inferred"] = "is_test" not in record.metadata
            is_test = record.metadata.get("is_test", max(observed) <= self.config.validation_cut)
            if is_test and max(cycles) > self.config.validation_cut:
                leaking_test.append(battery_id)
            record.metadata["is_test"] = is_test
            for row in record.rows:
                row["is_test"] = is_test
        if duplicates:
            raise ValueError(f"duplicate cycle numbers found for batteries: {', '.join(duplicates[:8])}")
        if no_soh:
            raise ValueError(f"fewer than three finite SOH observations for batteries: {', '.join(no_soh[:8])}")
        if leaking_test:
            raise ValueError(
                f"test batteries contain cycles beyond validation_cut={self.config.validation_cut}: "
                f"{', '.join(leaking_test[:8])}; refusing a leakage-prone fit"
            )

    def input_summary(self) -> dict[str, int]:
        """Describe the split without fitting, exporting, or printing cell identifiers."""
        if not self.records:
            raise ValueError("load a valid cycle table before checking the split")
        cells = [record.metadata for record in self.records.values()]
        n_test = sum(cell["is_test"] for cell in cells)
        return {
            "validation_cut": self.config.validation_cut,
            "cycle_rows": len(self.cycles),
            "skipped_cycle_rows": self._skipped_rows,
            "unused_summary_rows": self._unused_summary_rows,
            "n_batteries": len(cells),
            "n_train": len(cells) - n_test,
            "n_test": n_test,
            "n_inferred_train": sum(cell["split_inferred"] and not cell["is_test"] for cell in cells),
            "n_inferred_test": sum(cell["split_inferred"] and cell["is_test"] for cell in cells),
        }

    def q3_windows(self) -> tuple[int, ...]:
        """Return unique eligible cutoffs in the configured tie-breaking order."""
        return tuple(int(n) for n in dict.fromkeys(self.config.prediction_windows)
                     if n <= self.config.validation_cut)

    def _validation_sample(
        self, window: int, *, coverage: bool = False
    ) -> tuple[np.ndarray, list[tuple[BatteryRecord, np.ndarray]]]:
        """Select cells and truth before fitting. A gap never shifts a cycle number."""
        common = self.config.q3_validation == "common"
        required = self.q3_windows() if common else (window,)
        after = self.config.validation_cut if common or coverage else window
        cycles = np.arange(after + 1, self.config.validation_end + 1)
        sample = []
        if window not in required:
            return cycles, sample
        for _, record in sorted(self.records.items()):
            if record.metadata["is_test"]:
                continue
            column = self._soh_column(record.rows)
            observed = {int(row["cycle"]): row[column] for row in record.rows if np.isfinite(row[column])}
            if max(observed) < self.config.validation_end:
                continue
            actual = np.array([observed.get(int(c), np.nan) for c in cycles])
            if not np.any(np.isfinite(actual)):
                continue
            if all(len(self._window_series(record, n)[0]) >= 3 for n in required):
                sample.append((record, actual))
        return cycles, sample

    def q3_window_summary(self, window: int) -> dict[str, int]:
        """Count usable test prefixes and validation points without fitting or exporting."""
        if not self.records:
            raise ValueError("load a valid cycle table before checking the window")
        if (isinstance(window, bool) or not isinstance(window, (int, np.integer))
                or not 1 <= window <= self.config.validation_cut):
            raise ValueError("Q3 window must be a positive cycle up to validation_cut")
        window = int(window)
        if self.config.q3_validation == "common" and window not in self.q3_windows():
            raise ValueError("common validation needs a configured candidate window")
        _, sample = self._validation_sample(window)
        return self._window_counts(window, sample)

    def q3_window_summaries(self) -> list[dict[str, int]]:
        """Preview all cutoffs, computing the common training sample only once."""
        if not self.records:
            raise ValueError("load a valid cycle table before checking the windows")
        windows = self.q3_windows()
        if not windows or self.config.q3_validation != "common":
            return [self.q3_window_summary(n) for n in windows]
        _, sample = self._validation_sample(windows[0])
        return [self._window_counts(n, sample) for n in windows]

    def _window_counts(self, window: int, sample: list[tuple[BatteryRecord, np.ndarray]]) -> dict[str, int]:
        tests = [r for r in self.records.values() if r.metadata["is_test"]]
        ready = sum(len(self._window_series(r, window)[0]) >= 3 for r in tests)
        return {"window": window, "n_test_ready": ready, "n_test_insufficient": len(tests) - ready,
                "n_validation_cells": len(sample),
                "n_validation_points": sum(int(np.isfinite(actual).sum()) for _, actual in sample)}

    def _merge_metadata(self) -> None:
        by_id = {}
        for meta in self.summary:
            bid = meta.get("battery_id")
            if not bid:
                continue
            if bid in by_id:
                raise ValueError(f"duplicate battery_id in battery_summary: {bid}")
            by_id[bid] = meta

        # Resolve the split across both tables before filling any missing fields.
        for row in self.cycles:
            bid = row.get("battery_id")
            if not bid:
                continue
            meta = by_id.setdefault(bid, {"battery_id": bid})
            if "is_test" in row:
                if "is_test" in meta and row["is_test"] != meta["is_test"]:
                    raise ValueError(f"conflicting is_test labels for battery {bid}")
                meta["is_test"] = row["is_test"]
            for key in ("policy", "batch", "c1", "q1", "c2"):
                if key in row:
                    meta.setdefault(key, row[key])
        self.summary = list(by_id.values())
        for row in self.cycles:
            meta = by_id.get(row.get("battery_id"), {})
            for key in ("policy", "batch", "c1", "q1", "c2"):
                if key in meta:
                    row.setdefault(key, meta[key])

    def _preprocess(self) -> None:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in self.cycles:
            bid = str(row.get("battery_id", ""))
            if not bid:
                continue
            row["battery_id"] = bid
            row["cycle"] = _num(row, "cycle")
            if not np.isfinite(row["cycle"]):
                continue
            row["soh"] = _num(row, "soh")
            row["soh_smooth"] = _num(row, "soh_smooth")
            row["ir"] = _num(row, "ir")
            row["tavg"] = _num(row, "tavg")
            row["chargetime"] = _num(row, "chargetime")
            if row["ir"] == 0:
                row["ir"] = float("nan")
                row["ir_zero_to_nan"] = True
            else:
                row["ir_zero_to_nan"] = False
            row["soh_gt1_flag"] = bool(np.isfinite(row["soh"]) and row["soh"] > 1.0)
            row["soh_smooth_gt1_flag"] = bool(np.isfinite(row["soh_smooth"]) and row["soh_smooth"] > 1.0)
            grouped.setdefault(bid, []).append(row)
        metadata = {row["battery_id"]: row for row in self.summary}
        for bid, rows in grouped.items():
            rows.sort(key=_sort_key)
            # Officially remove battery 1 cycle 12, but retain it as an
            # interpolated row so cycle alignment remains reproducible.
            if bid in {"1", "battery1", "电池1"}:
                for index, row in enumerate(rows):
                    if int(row["cycle"]) == 12:
                        neighbours = []
                        if index > 0:
                            neighbours.append(rows[index - 1])
                        if index + 1 < len(rows):
                            neighbours.append(rows[index + 1])
                        for key in ("soh", "soh_smooth"):
                            values = [to_float(x.get(key)) for x in neighbours if np.isfinite(to_float(x.get(key)))]
                            if len(values) >= 2:
                                row[key] = float(np.mean(values))
                        row["official_cycle_12_interpolated"] = True
                        break
            self.records[bid] = BatteryRecord(bid, rows, metadata[bid])
        retained = [row for record in self.records.values() for row in record.rows]
        self._skipped_rows = len(self.cycles) - len(retained)
        self.cycles = retained

    def _soh_column(self, rows: list[dict[str, Any]]) -> str:
        raw = np.array([_num(row, "soh") for row in rows])
        smooth = np.array([_num(row, "soh_smooth") for row in rows])
        valid_smooth = np.isfinite(smooth)
        overlap = valid_smooth & np.isfinite(raw)
        if np.sum(valid_smooth) < 3 or not np.any(overlap):
            return "soh"
        smooth_diff = np.diff(smooth[valid_smooth])
        violation = float(np.mean(smooth_diff > 1e-6)) if len(smooth_diff) else 1.0
        deviation = float(np.mean(np.abs(smooth[overlap] - raw[overlap])))
        # The scheme declares smooth SOH as the main口径 only after checking
        # monotonicity and closeness; raw SOH remains a robustness column.
        return "soh_smooth" if violation <= 0.15 and deviation <= 0.03 else "soh"

    def build_metrics(self) -> list[dict[str, Any]]:
        if not self.records:
            raise ValueError("load a valid cycle table before fitting")
        self.metrics = []
        self.curve_fits = {}
        for bid, record in sorted(self.records.items()):
            rows = record.rows
            column = self._soh_column(rows)
            x = np.array([_num(row, "cycle") for row in rows], dtype=float)
            y = np.array([_num(row, column) for row in rows], dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            fits = fit_all_curves(x[valid], y[valid], threshold=self.config.threshold)
            self.curve_fits[bid] = fits
            meta = record.metadata
            eol_values = {f"eol_{name}": fit.eol for name, fit in fits.items()}
            eol_median, eol_spread = _eol_summary(fits)
            first_n = valid & (x <= self.config.validation_cut)
            first_x, first_y = x[first_n], y[first_n]
            late = valid & (x >= self.config.validation_cut - 20)
            end_cycle = float(np.max(x[valid])) if np.any(valid) else float("nan")
            row = {
                "battery_id": bid,
                "policy": meta.get("policy", "unknown"),
                "batch": meta.get("batch", "unknown"),
                "c1": _num(meta, "c1"), "q1": _num(meta, "q1"), "c2": _num(meta, "c2"),
                "is_test": meta["is_test"],
                "soh_column_main": column,
                "n_cycles": int(np.sum(valid)),
                "end_cycle": end_cycle,
                "end_soh": float(y[np.flatnonzero(valid)[-1]]) if np.any(valid) else float("nan"),
                "slope_first150": _linear_slope(first_x, first_y),
                "slope_last20": _linear_slope(x[late], y[late]),
                "mean_tavg": _median_or_nan(_num(r, "tavg") for r in rows),
                "mean_ir": _median_or_nan(_num(r, "ir") for r in rows),
                "mean_chargetime": _median_or_nan(_num(r, "chargetime") for r in rows),
                "soh_gt1_count": int(sum(bool(r.get("soh_gt1_flag")) for r in rows)),
                "smooth_monotonic_violation": self._monotonic_violation(rows, "soh_smooth"),
                "raw_smooth_mae": self._raw_smooth_mae(rows),
                "eol_median": eol_median,
                "eol_spread": eol_spread,
            }
            row.update(eol_values)
            self.metrics.append(row)
        return self.metrics

    def eol_diagnostics(self) -> dict[str, float | int]:
        """Count raw downward crossings once per cell, independently of fitted lifetimes."""
        if not self.metrics:
            self.build_metrics()
        threshold = self.config.threshold
        eligible = crossings = 0
        for record in self.records.values():
            raw = [row["soh"] for row in record.rows
                   if not row.get("official_cycle_12_interpolated") and np.isfinite(row["soh"])]
            if len(raw) >= 2:
                eligible += 1
                crossings += any(a > threshold >= b for a, b in zip(raw, raw[1:]))
        spread = [row["eol_spread"] for row in self.metrics if np.isfinite(row["eol_spread"])]
        return {
            "threshold": threshold, "n_raw_eligible": eligible, "n_raw_crossings": crossings,
            "spread_warning": self.config.spread_warning, "n_complete_spreads": len(spread),
            "n_high_spreads": sum(value > self.config.spread_warning for value in spread),
        }

    @staticmethod
    def _monotonic_violation(rows: list[dict[str, Any]], column: str) -> float:
        y = np.array([_num(r, column) for r in rows], dtype=float)
        y = y[np.isfinite(y)]
        return float(np.mean(np.diff(y) > 1e-6)) if len(y) > 1 else float("nan")

    @staticmethod
    def _raw_smooth_mae(rows: list[dict[str, Any]]) -> float:
        raw = np.array([_num(r, "soh") for r in rows])
        smooth = np.array([_num(r, "soh_smooth") for r in rows])
        valid = np.isfinite(raw) & np.isfinite(smooth)
        return float(np.mean(np.abs(raw[valid] - smooth[valid]))) if np.any(valid) else float("nan")

    def run_q1(self) -> dict[str, Any]:
        if not self.metrics:
            self.build_metrics()
        by_policy: dict[str, list[dict[str, Any]]] = {}
        for row in self.metrics:
            by_policy.setdefault(str(row["policy"]), []).append(row)
        groups = []
        for policy, rows in sorted(by_policy.items()):
            eol = np.array([to_float(r.get("eol_median")) for r in rows])
            end_soh = np.array([to_float(r.get("end_soh")) for r in rows])
            slope = np.array([to_float(r.get("slope_first150")) for r in rows])
            groups.append({
                "policy": policy, "n": len(rows),
                "eol_mean": float(np.nanmean(eol)) if np.any(np.isfinite(eol)) else float("nan"),
                "eol_median": _median_or_nan(eol),
                "eol_min": float(np.nanmin(eol)) if np.any(np.isfinite(eol)) else float("nan"),
                "eol_max": float(np.nanmax(eol)) if np.any(np.isfinite(eol)) else float("nan"),
                "end_soh_mean": _median_or_nan(end_soh), "slope_first150_mean": _median_or_nan(slope),
                "eol_spread_warning": bool(np.any([to_float(r.get("eol_spread")) > self.config.spread_warning for r in rows])),
                "representative_battery": str(rows[int(np.nanargmin(np.abs(eol - np.nanmedian(eol))))]["battery_id"]) if np.any(np.isfinite(eol)) else "",
            })
        self.q1 = {"battery_metrics": self.metrics, "policy_summary": groups,
                   "weibull": self._weibull_per_policy(by_policy)}
        return self.q1

    @staticmethod
    def _weibull_per_policy(by_policy: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        """Fit policy-level Weibull distributions while flagging small groups."""
        output = []
        for policy, rows in sorted(by_policy.items()):
            eol = np.array([to_float(row.get("eol_median")) for row in rows])
            eol = eol[np.isfinite(eol) & (eol > 0)]
            record = {"policy": policy, "n": int(len(eol)), "small_n": bool(len(eol) < 4)}
            if len(eol) < 3:
                record["fit_status"] = "insufficient_samples"
            elif _constant_lifetimes(eol):
                record["fit_status"] = "constant_response"
            else:
                try:
                    shape, _, scale = map(float, stats.weibull_min.fit(eol, floc=0))
                    if not all(math.isfinite(x) and x > 0 for x in (shape, scale)):
                        raise ValueError("invalid Weibull parameters")
                    median = scale * math.log(2) ** (1.0 / shape)
                    mean = scale * math.gamma(1.0 + 1.0 / shape)
                    if not all(math.isfinite(x) and x > 0 for x in (median, mean)):
                        raise ValueError("invalid Weibull summary")
                    record.update({"fit_status": "ok", "weibull_shape": shape, "weibull_scale": scale,
                                   "weibull_median": median, "weibull_mean": mean})
                except (ValueError, FloatingPointError, OverflowError, stats.FitError):
                    record["fit_status"] = "invalid_fit"
            output.append(record)
        return output

    def _q2_design(self, rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
        c1 = np.array([_num(r, "c1") for r in rows])
        q1 = np.array([_num(r, "q1") for r in rows])
        c2 = np.array([_num(r, "c2") for r in rows])
        tavg = np.array([_num(r, "mean_tavg") for r in rows])
        # _q2_rows has already normalized Q1 and replaced unused single-stage C2.
        cavg = 0.8 / np.maximum(q1 / np.maximum(c1, 1e-8) + (0.8 - q1) / np.maximum(c2, 1e-8), 1e-8)
        # high_SOC_share=(0.8-Q1)/0.8 is exactly collinear with Q1 and is omitted.
        X = np.column_stack([c1, q1, c2, cavg,
                             np.nan_to_num(tavg, nan=np.nanmedian(tavg) if np.any(np.isfinite(tavg)) else 0.0)])
        return X, ["C1", "Q1_fraction", "C2", "C_avg", "Tavg"]

    @staticmethod
    def _random_intercept_lme(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
        """Fit ``y = X beta + batch_random_intercept + error`` by profiled ML."""
        levels = list(dict.fromkeys(map(str, groups)))
        design = np.asarray(X, dtype=float)
        if len(levels) < 2:
            beta, *_ = np.linalg.lstsq(design, y, rcond=None)
            residual = y - design @ beta
            sigma2 = float(np.sum(residual**2) / max(len(y) - design.shape[1], 1))
            covariance = sigma2 * np.linalg.pinv(design.T @ design)
            return {"beta": beta, "covariance": covariance, "residual": residual,
                    "sigma_e": math.sqrt(max(sigma2, 0.0)), "sigma_batch": 0.0,
                    "converged": True, "method": "OLS fallback: one batch"}
        Z = np.column_stack([(groups.astype(str) == level).astype(float) for level in levels])

        def profile(log_scales: np.ndarray, return_fit: bool = False) -> Any:
            if np.any(~np.isfinite(log_scales)) or np.any(np.abs(log_scales) > 12):
                return (1e100 if not return_fit else (np.zeros(design.shape[1]), np.eye(design.shape[1]),
                                                       np.zeros_like(y), 1.0, 1.0))
            sigma_e2, sigma_b2 = np.exp(2 * log_scales[0]), np.exp(2 * log_scales[1])
            # Woodbury inverse avoids pinv(V) warnings when the two-batch
            # covariance has repeated rows and a variance is near zero.
            ratio = sigma_b2 / max(sigma_e2, 1e-300)
            middle = np.linalg.inv(np.eye(len(levels)) + ratio * (Z.T @ Z))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                Vinv = np.eye(len(y)) / sigma_e2 - (sigma_b2 / max(sigma_e2**2, 1e-300)) * Z @ middle @ Z.T
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                normal = design.T @ Vinv @ design
                ridge = max(float(np.trace(normal)) * 1e-10 / max(design.shape[1], 1), 1e-16)
                normal_reg = normal + ridge * np.eye(design.shape[1])
                covariance = np.linalg.inv(normal_reg)
                beta = covariance @ design.T @ Vinv @ y
                residual = y - design @ beta
                group_sizes = np.sum(Z, axis=0)
                logdet = (len(y) - len(levels)) * math.log(sigma_e2) + float(np.sum(np.log(sigma_e2 + sigma_b2 * group_sizes)))
                objective = 0.5 * (logdet + residual @ Vinv @ residual + len(y) * math.log(2 * math.pi))
            if return_fit:
                return beta, covariance, residual, math.sqrt(sigma_e2), math.sqrt(sigma_b2)
            return float(objective) if np.isfinite(objective) else 1e100

        scale = max(float(np.std(y)), 1e-4)
        result = minimize(profile, np.log([scale, scale]), method="L-BFGS-B", bounds=[(-2, 12), (-2, 12)],
                          options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
        beta, covariance, residual, sigma_e, sigma_b = profile(result.x, return_fit=True)
        return {"beta": beta, "covariance": covariance, "residual": residual,
                "sigma_e": sigma_e, "sigma_batch": sigma_b, "converged": bool(result.success),
                "method": "random-intercept ML/GLS", "optimizer_message": str(result.message)}

    def _checked_q2_fit(
        self, design: np.ndarray, y: np.ndarray, batches: np.ndarray
    ) -> tuple[str, dict[str, int], dict[str, Any] | None]:
        """Check the unregularized design before fitting a full or reduced sample."""
        rank = int(np.linalg.matrix_rank(design))
        stats = {"rank": rank, "columns": design.shape[1], "residual_df": len(y) - rank}
        if rank < design.shape[1]:
            return "rank_deficient", stats, None
        if len(y) <= rank:
            return "no_residual_df", stats, None
        if _constant_lifetimes(y):
            return "constant_response", stats, None
        try:
            fit = self._random_intercept_lme(design, y, batches)
        except (np.linalg.LinAlgError, FloatingPointError):
            return "invalid_fit", stats, None
        if not fit["converged"]:
            return "not_converged", stats, None
        if (not all(np.all(np.isfinite(fit[k])) for k in ("beta", "covariance", "residual"))
                or np.any(np.diag(fit["covariance"])[1:] <= 0)):
            return "invalid_fit", stats, None
        return "ok", stats, fit

    def _q2_rows(self) -> list[dict[str, Any]]:
        rows = []
        for row in self.metrics:
            if not np.isfinite(to_float(row.get("eol_median"))):
                continue
            strategy = self._normalise_strategy(row.get("c1"), row.get("q1"), row.get("c2"))
            if strategy is not None:
                c1, q1, c2 = strategy
                rows.append({**row, "c1": c1, "q1": q1, "c2": c2})
        return rows

    def run_q2(self) -> dict[str, Any]:
        if not self.metrics:
            self.build_metrics()
        n_finite = sum(math.isfinite(to_float(r.get("eol_median"))) for r in self.metrics)
        rows = self._q2_rows()
        if len(rows) < 4:
            self.q2 = {"status": "insufficient_strategy_covariates", "effects": [], "vif": [],
                       "n": len(rows), "n_excluded_missing_strategy": n_finite - len(rows)}
            return self.q2
        X, names = self._q2_design(rows)
        y = np.array([to_float(r["eol_median"]) for r in rows])
        Xs, _, _ = standardise(X)
        batches = np.array([str(r.get("batch", "unknown")) for r in rows])
        X_lme = np.column_stack([np.ones(len(rows)), Xs])
        status, diagnostics, lme_fit = self._checked_q2_fit(X_lme, y, batches)
        # The permutation test compares policy groups without using the fixed-effect coefficients.
        group_test = self._permutation_group_test(rows, y)
        self.q2 = {"status": status, "n": len(rows), "feature_names": names,
                   "n_excluded_missing_strategy": n_finite - len(rows), "design": diagnostics,
                   "vif": [], "effects": [], "group_test": group_test}
        if lme_fit is None:
            return self.q2

        vif = []
        for j, name in enumerate(names):
            target = Xs[:, j]
            others = np.delete(Xs, j, axis=1)
            design = np.column_stack([np.ones(len(rows)), others])
            beta, *_ = np.linalg.lstsq(design, target, rcond=None)
            r2 = _r2(target, design @ beta)
            vif.append({"feature": name, "vif": float(1.0 / max(1.0 - r2, 1e-8))})
        beta, cov, residual = lme_fit["beta"], lme_fit["covariance"], lme_fit["residual"]
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        effects = []
        p_values = []
        for j, name in enumerate(names, start=1):
            z = float(beta[j] / se[j]) if se[j] > 0 else float("nan")
            p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan")
            p_values.append(p)
            effects.append({"feature": name, "coefficient_per_1sd": float(beta[j]),
                            "se": float(se[j]), "z": z, "p_value": p,
                            "ci_low": float(beta[j] - 1.96 * se[j]), "ci_high": float(beta[j] + 1.96 * se[j])})
        order = np.argsort(np.nan_to_num(p_values, nan=1.0))
        qvals = np.full(len(p_values), np.nan)
        running = 1.0
        m = len(p_values)
        for rank, index in reversed(list(enumerate(order, start=1))):
            p = p_values[index]
            running = min(running, p * m / rank) if np.isfinite(p) else running
            qvals[index] = running
        for row, qval in zip(effects, qvals):
            row["bh_fdr_q"] = float(qval)
        elastic = elastic_net_coordinate_descent(Xs, y, alpha=0.05, l1_ratio=0.5)
        self.q2.update({
            "vif": vif, "effects": effects, "elastic_net_std_coefficients": dict(zip(names, map(float, elastic))),
            "lme": {"random_intercept_group": "batch", "batch_levels": list(dict.fromkeys(batches)),
                    "rmse": float(np.sqrt(np.mean(residual**2))), "converged": lme_fit["converged"],
                    "sigma_e": lme_fit["sigma_e"], "sigma_batch": lme_fit["sigma_batch"],
                    "implementation": lme_fit["method"], "optimizer_message": lme_fit.get("optimizer_message")},
        })
        return self.q2

    def _permutation_group_test(self, rows: list[dict[str, Any]], y: np.ndarray) -> dict[str, Any]:
        labels = np.array([str(r.get("policy", "unknown")) for r in rows])
        batches = np.array([str(r.get("batch", "unknown")) for r in rows])
        unique = np.unique(labels)
        if not any(len(set(labels[batches == b])) > 1 for b in np.unique(batches)):
            reason = "no_within_batch_contrast"
        elif _constant_lifetimes(y):
            reason = "constant_response"
        else:
            reason = None
        if reason:
            return {"method": "batch-stratified permutation ANOVA", "p_value": float("nan"),
                    "groups": int(len(unique)), "reason": reason}
        grand = float(np.mean(y))
        observed = sum(np.sum(labels == group) * (np.mean(y[labels == group]) - grand) ** 2 for group in unique)
        greater = 0
        rng = np.random.default_rng(self.config.random_seed)
        for _ in range(self.config.permutation_count):
            shuffled = labels.copy()
            for batch in np.unique(batches):
                indices = np.flatnonzero(batches == batch)
                shuffled[indices] = rng.permutation(labels[indices])
            stat = sum(np.sum(shuffled == group) * (np.mean(y[shuffled == group]) - grand) ** 2 for group in unique)
            greater += int(stat >= observed - 1e-12)
        return {"method": "batch-stratified permutation ANOVA", "groups": int(len(unique)), "statistic": float(observed),
                "p_value": float((greater + 1) / (self.config.permutation_count + 1))}

    @staticmethod
    def _window_rows(record: BatteryRecord, cut: int) -> list[dict[str, Any]]:
        rows = [row for row in record.rows if row["cycle"] <= cut]
        # The cycle-12 correction uses the following observation. If that
        # neighbour is outside this window, the corrected point is unavailable.
        if rows and rows[-1].get("official_cycle_12_interpolated"):
            rows.pop()
        return rows

    def _window_series(self, record: BatteryRecord, cut: int) -> tuple[np.ndarray, np.ndarray]:
        rows = self._window_rows(record, cut)
        column = self._soh_column(rows)
        x = np.array([row["cycle"] for row in rows], dtype=float)
        y = np.array([row[column] for row in rows], dtype=float)
        valid = np.isfinite(y)
        return x[valid], y[valid]

    def _early_features(self, record: BatteryRecord, n: int) -> dict[str, float]:
        rows = self._window_rows(record, n)
        column = self._soh_column(rows)
        all_cycle = np.array([_num(r, "cycle") for r in rows])
        all_soh = np.array([_num(r, column) for r in rows])
        valid = np.isfinite(all_cycle) & np.isfinite(all_soh)
        cycle, soh = all_cycle[valid], all_soh[valid]
        diff = np.diff(soh) if len(soh) > 1 else np.array([])
        ir = np.array([_num(r, "ir") for r in rows])
        temp = np.array([_num(r, "tavg") for r in rows])
        charge = np.array([_num(r, "chargetime") for r in rows])
        ir_valid = np.isfinite(all_cycle) & np.isfinite(ir)
        temp_valid = np.isfinite(all_cycle) & np.isfinite(temp)
        charge_valid = np.isfinite(all_cycle) & np.isfinite(charge)
        return {"soh_last": float(soh[-1]) if len(soh) else float("nan"),
                "soh_slope": _linear_slope(cycle, soh),
                "soh_diff_std": float(np.std(diff)) if len(diff) else float("nan"),
                "ir_last": float(ir[np.flatnonzero(np.isfinite(ir))[-1]]) if np.any(np.isfinite(ir)) else float("nan"),
                "ir_slope": _linear_slope(all_cycle[ir_valid], ir[ir_valid]),
                "tavg_mean": _median_or_nan(temp), "tavg_slope": _linear_slope(all_cycle[temp_valid], temp[temp_valid]),
                "chargetime_mean": _median_or_nan(charge),
                "chargetime_slope": _linear_slope(all_cycle[charge_valid], charge[charge_valid])}

    def _predict_curve(self, record: BatteryRecord, cut: int, end: int, method: str) -> tuple[np.ndarray, float]:
        x, y = self._window_series(record, cut)
        fits = fit_all_curves(x, y, threshold=self.config.threshold)
        fit = fits.get(method)
        if fit is None:
            return np.full(end - cut, np.nan), float("nan")
        future_x = np.arange(cut + 1, end + 1, dtype=float)
        return fit.predict(future_x), fit.eol

    def run_q3(self) -> dict[str, Any]:
        if not self.metrics:
            self.build_metrics()
        validation_rows = []
        incomplete_candidates = 0
        windows = self.q3_windows()
        common = self.config.q3_validation == "common"
        shared = self._validation_sample(windows[0]) if common and windows else None
        for n in windows:
            target_cycles, sample = shared if shared is not None else self._validation_sample(n)
            # Reuse the three fitted curves within this window only.
            fitted = []
            for record, actual in sample:
                x, y = self._window_series(record, n)
                fits = fit_all_curves(x, y, threshold=self.config.threshold)
                fitted.append((record, actual, fits))
            for method in ("linear", "power", "gpr"):
                actual_all, predicted_all = [], []
                eol_errors = []
                cells = 0
                complete = True
                for record, actual, fits in fitted:
                    fit = fits.get(method)
                    if fit is None:
                        if common:
                            complete = False
                            break
                        continue
                    pred = fit.predict(target_cycles)
                    valid = np.isfinite(actual) & np.isfinite(pred)
                    if common and not np.array_equal(valid, np.isfinite(actual)):
                        # A candidate cannot improve its rank by dropping hard targets.
                        complete = False
                        break
                    if not np.any(valid):
                        continue
                    cells += 1
                    actual_all.extend(actual[valid])
                    predicted_all.extend(pred[valid])
                    full_fit = self.curve_fits.get(record.battery_id, {}).get("gpr")
                    if full_fit is not None and np.isfinite(fit.eol) and np.isfinite(full_fit.eol):
                        eol_errors.append(fit.eol - full_fit.eol)
                if not complete:
                    incomplete_candidates += 1
                    continue
                if not actual_all:
                    continue
                a, p = np.asarray(actual_all), np.asarray(predicted_all)
                errors = np.abs(a - p)
                validation_rows.append({
                    "window": n, "method": method, "n_points": len(a), "n_cells": cells,
                    "rmse": float(np.sqrt(np.mean(errors ** 2))),
                    "mae": float(np.mean(errors)),
                    "mape_pct": float(np.mean(errors / np.maximum(np.abs(a), 1e-8)) * 100),
                    "r2": _r2(a, p),
                    "eol_proxy_mae": float(np.mean(np.abs(eol_errors))) if eol_errors else float("nan"),
                    "validation_mode": self.config.q3_validation,
                    "validation_start": int(target_cycles[0]), "validation_end": int(target_cycles[-1]),
                })
        if validation_rows:
            # Primary judge is trajectory RMSE; MAE is the tie-breaker.
            best = min(validation_rows, key=lambda row: (to_float(row["rmse"]), to_float(row["mae"])))
            selected_method = best["method"]
            selected_window = int(best["window"])
        else:
            best = {}
            selected_method = "gpr"
            selected_window = max(windows, default=self.config.validation_cut)

        # Select the observation cutoff on training cells only. The requested
        # forecast horizon stays fixed, even for short observation windows.
        future = np.arange(self.config.validation_cut + 1, self.config.validation_end + 1, dtype=float)
        test_predictions = []
        test_records = []
        insufficient = 0
        for metric in self.metrics:
            if not metric["is_test"]:
                continue
            record = self.records[str(metric["battery_id"])]
            x, y = self._window_series(record, selected_window)
            if len(x) < 3:
                insufficient += 1
                continue
            test_records.append(record)
            fits = fit_all_curves(x, y, threshold=self.config.threshold)
            _, spread = _eol_summary(fits)
            for method, fit in fits.items():
                values = fit.predict(future)
                stds = fit.predict_std(future)[1] if method == "gpr" else np.full_like(future, np.nan)
                row_base = {"battery_id": record.battery_id, "policy": metric["policy"], "method": method,
                            "window": selected_window, "n_observations": len(x), "last_observed_cycle": int(x[-1])}
                for cycle, value, std in zip(future.astype(int), values, stds):
                    test_predictions.append({**row_base, "cycle": int(cycle), "soh_pred": float(value),
                                             "soh_pred_sd": float(std), "eol": fit.eol, "eol_spread": spread})
        # Early-feature regression is an interpretable Severson-style companion
        # model. It predicts log10(EoL) from observable early summaries.
        feature_names = ["soh_last", "soh_slope", "soh_diff_std", "ir_last", "ir_slope", "tavg_mean", "tavg_slope", "chargetime_mean", "chargetime_slope"]
        def early_vector(rec: BatteryRecord) -> np.ndarray:
            features = self._early_features(rec, selected_window)
            return np.array([features[name] for name in feature_names])

        train = [row for row in self.metrics if not row["is_test"] and np.isfinite(row["eol_median"])
                 and row["eol_median"] > 0
                 and len(self._window_series(self.records[row["battery_id"]], selected_window)[0]) >= 3]
        severson_predictions = []
        if len(train) >= 4 and test_records:
            features = np.array([early_vector(self.records[row["battery_id"]]) for row in train])
            available = np.any(np.isfinite(features), axis=0)
            design, fmean, fscale = standardise(features[:, available])
            target = np.log10([row["eol_median"] for row in train])
            coef = ridge_fit(np.column_stack([np.ones(len(train)), design]), target, alpha=1.0)
            for rec in test_records:
                raw_f = early_vector(rec)[available]
                scaled = np.nan_to_num((raw_f - fmean) / fscale)
                predicted = float(10 ** (np.r_[1.0, scaled] @ coef))
                severson_predictions.append({"battery_id": rec.battery_id, "window": selected_window,
                                              "eol_pred_severson_style": predicted})
        self.q3 = {"status": "ok", "validation": validation_rows, "selected_method": selected_method,
                   "selected_window": selected_window, "selected_validation": best,
                   "validation_mode": self.config.q3_validation, "incomplete_candidates": incomplete_candidates,
                   "selection_source": "validation" if best else "fallback",
                   "n_test_predicted": len(test_records), "n_test_insufficient": insufficient,
                   "test_predictions": test_predictions, "early_feature_eol_predictions": severson_predictions,
                   "note": f"EoL errors use full-trajectory GPR at SOH={self.config.threshold:g} as a proxy. "
                           "They do not validate absolute lifetime."}
        return self.q3

    def _strategy_points(self) -> list[dict[str, Any]]:
        points = []
        seen = set()
        for row in self.metrics:
            strategy = self._normalise_strategy(row.get("c1"), row.get("q1"), row.get("c2"))
            if strategy is None:
                continue
            c1, q1, c2 = strategy
            key = (round(c1, 8), round(q1, 8), round(c2, 8))
            if key not in seen:
                points.append({"c1": c1, "q1": q1, "c2": c2, "policy": row["policy"], "observed": True})
                seen.add(key)
        return points

    @staticmethod
    def _normalise_strategy(c1_value: Any, q1_value: Any, c2_value: Any) -> tuple[float, float, float] | None:
        """Normalise a two-stage strategy and enforce the Q1=80% single-stage invariant."""
        c1, q1, c2 = to_float(c1_value), to_float(q1_value), to_float(c2_value)
        if not np.isfinite(q1):
            return None
        q1 = q1 / 100.0 if q1 > 1 else q1
        c1 = c1 if np.isfinite(c1) else c2
        c2 = c2 if np.isfinite(c2) else c1
        if not np.isfinite(c1) or c1 <= 0 or not 0 < q1 <= 0.8:
            return None
        if q1 >= 0.8 - 1e-12:
            c2 = c1
        if not np.isfinite(c2) or c2 <= 0:
            return None
        return float(c1), float(q1), float(c2)

    def _inside_convex_hull(self, candidate: np.ndarray, points: np.ndarray) -> bool:
        # A strict 3-D convex hull needs at least four non-coplanar points. For
        # the common Q1-plane layout, use a 2-D hull within that Q1 slice.
        if len(points) >= 4 and np.linalg.matrix_rank(points - points.mean(axis=0)) >= 3:
            try:
                hull = ConvexHull(points)
                return bool(np.all(hull.equations[:, :3] @ candidate + hull.equations[:, 3] <= 1e-8))
            except Exception:
                pass
        same_q = np.abs(points[:, 1] - candidate[1]) < 1e-8
        plane = points[same_q][:, [0, 2]]
        if len(plane) >= 3 and np.linalg.matrix_rank(plane - plane.mean(axis=0)) >= 2:
            try:
                hull = ConvexHull(plane)
                return bool(np.all(hull.equations[:, :2] @ candidate[[0, 2]] + hull.equations[:, 2] <= 1e-8))
            except Exception:
                pass
        return bool(np.all(candidate >= points.min(axis=0) - 1e-8) and np.all(candidate <= points.max(axis=0) + 1e-8))

    @staticmethod
    def _mahalanobis(candidate: np.ndarray, points: np.ndarray) -> float:
        mean = points.mean(axis=0)
        cov = np.cov(points.T) if len(points) > 3 else np.eye(3)
        cov = np.atleast_2d(cov) + 1e-6 * np.eye(3)
        delta = candidate - mean
        return float(np.sqrt(max(delta @ np.linalg.pinv(cov) @ delta, 0.0)))

    def _time_model(self, point: dict[str, Any], cv_offset: float) -> float:
        q = float(point["q1"])
        c1, c2 = float(point["c1"]), float(point["c2"])
        t1 = q / max(c1, 1e-8)
        t2 = (0.8 - q) / max(c2, 1e-8) if q < 0.8 else 0.0
        return float(60.0 * max(t1 + t2, 0.0) + cv_offset)

    def run_q4(self) -> dict[str, Any]:
        if not self.metrics:
            self.build_metrics()
        points = self._strategy_points()
        if not points:
            self.q4 = {"status": "insufficient_strategy_parameters", "pareto": [], "recommendation": None}
            return self.q4
        observed = np.array([[p["c1"], p["q1"], p["c2"]] for p in points], dtype=float)
        cv_residuals = []
        for metric in self.metrics:
            if np.isfinite(to_float(metric.get("mean_chargetime"))):
                strategy = self._normalise_strategy(metric.get("c1"), metric.get("q1"), metric.get("c2"))
                if strategy is None:
                    continue
                p = dict(zip(("c1", "q1", "c2"), strategy))
                cv_residuals.append(to_float(metric["mean_chargetime"]) - self._time_model(p, 0.0))
        cv_offset = _median_or_nan(cv_residuals)
        if not np.isfinite(cv_offset):
            cv_offset = 0.0
        feature_rows = []
        for row in self.metrics:
            strategy = self._normalise_strategy(row.get("c1"), row.get("q1"), row.get("c2"))
            if np.isfinite(to_float(row.get("eol_median"))) and strategy is not None:
                feature_rows.append((row, strategy))
        if len(feature_rows) >= 4:
            X = []
            y = []
            for r, (c1, q, c2) in feature_rows:
                X.append([1, c1, q, c2, c1*c1, q*q, c2*c2, c1*q, q*c2, c1*c2])
                y.append(r["eol_median"])
            X = np.asarray(X); y = np.asarray(y)
            coef = ridge_fit(X, y, alpha=1e-2)
            predict_life = lambda p: float(np.dot(np.array([1, p[0], p[1], p[2], p[0]**2, p[1]**2, p[2]**2, p[0]*p[1], p[1]*p[2], p[0]*p[2]]), coef))
        else:
            nearest = np.array([to_float(r.get("eol_median")) for r in self.metrics if np.isfinite(to_float(r.get("eol_median")))])
            predict_life = lambda p: float(np.median(nearest)) if len(nearest) else float("nan")
        self._life_surrogate = predict_life
        candidates = []
        candidate_keys = set()
        for q in self.config.q1_grid:
            q = q / 100.0 if q > 1 else q
            for c1 in np.linspace(*self.config.c1_bounds, self.config.grid_size):
                for c2 in np.linspace(*self.config.c2_bounds, self.config.grid_size):
                    if q >= 0.8 - 1e-12:
                        c2 = c1
                    candidate = np.array([c1, q, c2])
                    key = tuple(np.round(candidate, 10))
                    if key in candidate_keys:
                        continue
                    candidate_keys.add(key)
                    if self._inside_convex_hull(candidate, observed):
                        life = predict_life(candidate)
                        if np.isfinite(life):
                            candidates.append({"c1": float(c1), "q1": float(q), "c2": float(c2),
                                               "charge_time_min": self._time_model({"c1": c1, "q1": q, "c2": c2}, cv_offset),
                                               "predicted_eol": life, "mahalanobis_distance": self._mahalanobis(candidate, observed),
                                               "observed": False})
        # Pareto minimises charge time and maximises lifetime.
        pareto = []
        for candidate in candidates:
            dominated = any(other["charge_time_min"] <= candidate["charge_time_min"] and other["predicted_eol"] >= candidate["predicted_eol"] and
                            (other["charge_time_min"] < candidate["charge_time_min"] or other["predicted_eol"] > candidate["predicted_eol"])
                            for other in candidates)
            if not dominated:
                pareto.append(candidate)
        pareto.sort(key=lambda r: (r["charge_time_min"], -r["predicted_eol"]))
        if pareto:
            # Knee proxy: normalise both objectives and choose the closest
            # point to the utopia (fastest + longest life).
            times = np.array([p["charge_time_min"] for p in pareto]); lives = np.array([p["predicted_eol"] for p in pareto])
            tn = (times - times.min()) / max(np.ptp(times), 1e-12)
            ln = (lives.max() - lives) / max(np.ptp(lives), 1e-12)
            index = int(np.argmin(tn**2 + ln**2))
            recommendation = dict(pareto[index], decision_rule="Pareto knee / utopia distance")
        else:
            recommendation = None
        status = "ok" if pareto else "no_finite_pareto_candidates"
        self.q4 = {"status": status, "cv_offset_min": float(cv_offset), "n_candidates": len(candidates),
                   "pareto": pareto, "recommendation": recommendation,
                   "bounds": {"c1": self.config.c1_bounds, "c2": self.config.c2_bounds, "q1_grid": self.config.q1_grid},
                   "note": "Search uses a deterministic grid equivalent to an epsilon-constraint Pareto sweep; candidates are filtered by the observed-strategy convex hull when geometry permits."}
        return self.q4

    def run_sobol_sensitivity(self, n_base: int = 256) -> list[dict[str, Any]]:
        """Estimate first-order and total Sobol indices for the Q4 surrogate.

        A six-dimensional Sobol sequence supplies independent A/B matrices;
        Jansen estimators are used because they are stable for small samples.
        """
        if not self.q4:
            self.run_q4()
        surrogate = self._life_surrogate
        if surrogate is None or n_base < 2:
            return []
        from scipy.stats import qmc

        exponent = int(math.ceil(math.log2(n_base)))
        unit = qmc.Sobol(d=6, scramble=True, seed=self.config.random_seed).random_base2(exponent)[:n_base]
        lower = np.array([self.config.c1_bounds[0], 0.19, self.config.c2_bounds[0]])
        upper = np.array([self.config.c1_bounds[1], 0.80, self.config.c2_bounds[1]])
        A = lower + (upper - lower) * unit[:, :3]
        B = lower + (upper - lower) * unit[:, 3:]

        def evaluate(matrix: np.ndarray) -> np.ndarray:
            return np.array([surrogate(row) for row in matrix], dtype=float)

        f_a, f_b = evaluate(A), evaluate(B)
        variance = float(np.var(np.concatenate([f_a, f_b]), ddof=1))
        if not np.isfinite(variance) or variance <= 1e-12:
            return []
        output = []
        for index, name in enumerate(("C1", "Q1_fraction", "C2")):
            ab = A.copy()
            ab[:, index] = B[:, index]
            f_ab = evaluate(ab)
            first = 1.0 - float(np.mean((f_b - f_ab) ** 2)) / (2.0 * variance)
            total = float(np.mean((f_a - f_ab) ** 2)) / (2.0 * variance)
            output.append({"parameter": name, "first_order": first, "total": total,
                           "n_base": int(n_base), "estimator": "Jansen"})
        return output

    def sensitivity_soh_truncation(self) -> list[dict[str, Any]]:
        """Recompute EoL after capping SOH at one, without altering source rows."""
        if not self.metrics:
            self.build_metrics()
        metric_by_id = {str(row["battery_id"]): row for row in self.metrics}
        output = []
        for battery_id, record in sorted(self.records.items()):
            column = self._soh_column(record.rows)
            x = np.array([_num(row, "cycle") for row in record.rows])
            y = np.minimum(np.array([_num(row, column) for row in record.rows]), 1.0)
            valid = np.isfinite(x) & np.isfinite(y)
            fits = fit_all_curves(x[valid], y[valid], threshold=self.config.threshold)
            eols = [fit.eol for fit in fits.values() if np.isfinite(fit.eol)]
            truncated = float(np.median(eols)) if eols else float("nan")
            original = to_float(metric_by_id[battery_id].get("eol_median"))
            delta = 100.0 * (truncated - original) / original if np.isfinite(original) and original else float("nan")
            output.append({"battery_id": battery_id, "policy": metric_by_id[battery_id].get("policy", ""),
                           "eol_median_original": original, "eol_median_truncated": truncated,
                           "delta_pct": delta})
        return output

    def run_all(self) -> dict[str, Any]:
        return {"q1": self.run_q1(), "q2": self.run_q2(), "q3": self.run_q3(), "q4": self.run_q4()}

    def export(self, output_dir: str | Path, data_source: str = "user_provided") -> Path:
        output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
        if not self.metrics:
            self.build_metrics()
        if not self.q1: self.run_q1()
        if not self.q2: self.run_q2()
        if not self.q3: self.run_q3()
        if not self.q4: self.run_q4()
        write_csv(output / "q1_battery_metrics.csv", self.metrics)
        write_csv(output / "q1_policy_summary.csv", self.q1.get("policy_summary", []))
        write_csv(output / "q1_weibull.csv", self.q1.get("weibull", []))
        trajectories = []
        for battery_id, record in self.records.items():
            column = self._soh_column(record.rows)
            for row in record.rows:
                trajectories.append({"battery_id": battery_id, "policy": row.get("policy", ""),
                                     "is_test": record.metadata["is_test"], "cycle": row.get("cycle"),
                                     "soh": row.get("soh"), "soh_smooth": row.get("soh_smooth"),
                                     "soh_main": row.get(column)})
        write_csv(output / "q1_soh_trajectories.csv", trajectories)
        write_csv(output / "q2_effects.csv", self.q2.get("effects", []))
        write_csv(output / "q2_vif.csv", self.q2.get("vif", []))
        write_csv(output / "q2_group_test.csv", [self.q2.get("group_test", {})])
        write_csv(output / "q3_validation.csv", self.q3.get("validation", []))
        write_csv(output / "q3_test_predictions.csv", self.q3.get("test_predictions", []))
        write_csv(output / "q3_early_feature_eol.csv", self.q3.get("early_feature_eol_predictions", []))
        write_csv(output / "q4_pareto.csv", self.q4.get("pareto", []))
        write_csv(output / "q4_sobol.csv", self.run_sobol_sensitivity())
        write_csv(output / "sensitivity_soh_truncation.csv", self.sensitivity_soh_truncation())
        (output / "q4_recommendation.json").write_text(json.dumps(_json_safe(self.q4.get("recommendation")), ensure_ascii=False, indent=2), encoding="utf-8")
        manifest = {"data_source": data_source, "synthetic_demo": data_source == "synthetic_demo",
                    "config": _json_safe(self.config.__dict__),
                    "q1": {"n_batteries": len(self.metrics), "n_policies": len(self.q1.get("policy_summary", [])),
                           "eol_diagnostics": self.eol_diagnostics()},
                    "q2": {"status": self.q2["status"], "n": self.q2["n"], "design": self.q2.get("design"),
                           "n_excluded_missing_strategy": self.q2["n_excluded_missing_strategy"],
                           "implementation": self.q2.get("lme", {}).get("implementation")},
                    "q3": {key: self.q3[key] for key in ("selected_method", "selected_window", "selection_source",
                                                          "validation_mode", "incomplete_candidates",
                                                          "n_test_predicted", "n_test_insufficient")},
                    "q4": {"status": self.q4.get("status"), "n_pareto": len(self.q4.get("pareto", []))}}
        (output / "manifest.json").write_text(json.dumps(_json_safe(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
        self._plot(output, data_source=data_source)
        return output

    def _plot(self, output: Path, data_source: str) -> None:
        from .figures import export_nature_figures

        export_nature_figures(self, output / "figures", data_source=data_source)
