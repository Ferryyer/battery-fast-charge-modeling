"""Small dependency-light tabular I/O layer.

CSV/TSV/JSON are supported directly. XLSX is supported when pandas is
installed, but the core pipeline intentionally does not require pandas.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any


ALIASES = {
    "battery_id": ["battery_id", "battery", "cell_id", "cell", "电池编号", "电池", "电芯编号"],
    "cycle": ["cycle", "cycle_index", "循环", "循环数", "循环编号"],
    "soh": ["soh", "SOH", "健康状态", "健康度"],
    "soh_smooth": ["soh_smooth", "SOH_smooth", "smooth_soh", "平滑SOH", "SOH平滑"],
    "ir": ["ir", "IR", "内阻", "内阻值"],
    "tavg": ["tavg", "Tavg", "temperature", "温度", "平均温度"],
    "chargetime": ["chargetime", "charge_time", "charging_time", "充电时间"],
    "policy": ["policy", "strategy", "策略", "充电策略"],
    "batch": ["batch", "batch_id", "dataset_id", "批次", "实验批次"],
    "c1": ["c1", "C1", "第一阶段倍率", "倍率1"],
    "q1": ["q1", "Q1", "第一阶段截止SOC", "截止SOC", "SOC1"],
    "c2": ["c2", "C2", "第二阶段倍率", "倍率2"],
    "is_test": ["is_test", "test", "prediction_test", "测试集", "预测集"],
}


def _normalise(text: str) -> str:
    return "".join(str(text).strip().lower().replace(" ", "").replace("-", "_").split())


_TEST_HEADERS = {_normalise(name) for name in ALIASES["is_test"]}


def _test_flag(value: Any) -> bool | None:
    """Parse a split marker without silently treating an unknown value as training."""
    if value is None:
        return None
    text = str(value).strip().casefold()
    if text in {"", "nan", "<na>"}:
        return None
    if re.fullmatch(r"[01](?:\.0+)?", text):
        return text.startswith("1")
    if text in {"true", "yes", "y", "test", "是", "测试", "测试集"}:
        return True
    if text in {"false", "no", "n", "train", "training", "否", "训练", "训练集"}:
        return False
    raise ValueError("invalid is_test marker, expected a boolean, 0/1, train/test or a blank")


def canonicalise_row(row: dict[str, Any]) -> dict[str, Any]:
    normalised = {_normalise(k): v for k, v in row.items()}
    out: dict[str, Any] = {}
    # Check every alias before normalization can overwrite conflicting columns.
    flags = {_test_flag(v) for k, v in row.items() if _normalise(k) in _TEST_HEADERS}
    flags.discard(None)
    if len(flags) > 1:
        raise ValueError("conflicting is_test columns in the same row")
    if flags:
        out["is_test"] = flags.pop()
    for canonical, names in ALIASES.items():
        if canonical == "is_test":
            continue
        for name in names:
            value = normalised.get(_normalise(name))
            if value not in (None, ""):
                out[canonical] = value
                break
    for key, value in row.items():
        if key not in out and key not in normalised and _normalise(key) not in _TEST_HEADERS:
            out[key] = value
    if "battery_id" in out:
        bid = out["battery_id"]
        if isinstance(bid, float):
            if not math.isfinite(bid):
                raise ValueError("missing or non-finite battery_id")
            if bid.is_integer():
                bid = int(bid)
        out["battery_id"] = str(bid).strip()
    return out


def read_table(path: str | Path) -> list[dict[str, Any]]:
    """Read a table as a list of dictionaries without requiring pandas."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            sample = handle.read(4096)
            handle.seek(0)
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
            rows = csv.DictReader(handle, dialect=dialect)
            headers = rows.fieldnames or []
            if any(headers.count(key) > 1 for key in headers if _normalise(key) in _TEST_HEADERS):
                raise ValueError("duplicate is_test header in cycle or summary table")
            return [canonicalise_row(dict(row)) for row in rows]
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("data", "rows", "records"):
                if key in payload:
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ValueError(f"JSON table must be a list of records: {path}")
        return [canonicalise_row(dict(row)) for row in payload]
    if suffix in {".xlsx", ".xls"}:
        try:
            import pandas as pd  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Reading XLSX requires pandas; export the sheet as CSV or install the optional XLSX dependency."
            ) from exc
        frame = pd.read_excel(path)
        return [canonicalise_row(row) for row in frame.to_dict(orient="records")]
    raise ValueError(f"Unsupported table format {suffix!r}; use CSV, TSV, JSON, or XLSX with pandas.")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def to_float(value: Any, default: float = float("nan")) -> float:
    if value is None or value == "":
        return default
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return default


def to_bool(value: Any) -> bool:
    return _test_flag(value) is True
