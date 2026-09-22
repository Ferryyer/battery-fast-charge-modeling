"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .demo import make_demo_data
from .pipeline import BatteryPipeline, PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Q1-Q4 fast-charging battery modeling.")
    parser.add_argument("--cycle-train", type=Path, help="cycle_train CSV/TSV/JSON/XLSX")
    parser.add_argument("--battery-summary", type=Path, help="battery_summary CSV/TSV/JSON/XLSX")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--demo", action="store_true", help="run a deterministic synthetic smoke dataset")
    parser.add_argument("--permutations", type=int, default=1000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.demo:
        cycle_train, summary = make_demo_data()
    elif args.cycle_train:
        cycle_train, summary = args.cycle_train, args.battery_summary
    else:
        raise SystemExit("Provide --cycle-train and optionally --battery-summary, or use --demo.")
    config = PipelineConfig(permutation_count=max(args.permutations, 1))
    source = "synthetic_demo" if args.demo else "user_provided"
    result_dir = BatteryPipeline(config).load(cycle_train, summary).export(args.output_dir, data_source=source)
    manifest = json.loads((result_dir / "manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({"output_dir": str(result_dir), **manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
