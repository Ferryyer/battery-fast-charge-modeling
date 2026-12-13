"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .demo import make_demo_data
from .pipeline import BatteryPipeline, PipelineConfig, soh_threshold


def q3_window(value: str) -> int:
    cutoff = int(value)
    if not 1 <= cutoff <= PipelineConfig.validation_cut:
        raise argparse.ArgumentTypeError(f"Q3 window must be between 1 and {PipelineConfig.validation_cut}")
    return cutoff


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--threshold", type=soh_threshold, default=PipelineConfig.threshold,
                        help="EoL SOH fraction in (0, 1] (default: %(default)s)")
    parser.add_argument("--q3-validation", choices=("per-window", "common"), default="per-window",
                        help="score from N+1 (default) or use the same training cells and cycles 151–200")
    parser.add_argument("--q3-window", type=q3_window, metavar="N",
                        help="fit Q3 through cycle N (1–150), keeping the forecast at cycles 151–200")


def model_config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        threshold=args.threshold,
        q3_validation=args.q3_validation,
        prediction_windows=(args.q3_window,) if args.q3_window is not None else PipelineConfig.prediction_windows,
        permutation_count=max(1, getattr(args, "permutations", PipelineConfig.permutation_count)),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Q1-Q4 fast-charging battery modeling.")
    add_model_arguments(parser)
    parser.add_argument("--cycle-train", type=Path, help="cycle_train CSV/TSV/JSON/XLSX")
    parser.add_argument("--battery-summary", type=Path, help="battery_summary CSV/TSV/JSON/XLSX")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--demo", action="store_true", help="run a deterministic synthetic smoke dataset")
    parser.add_argument("--check-input", action="store_true",
                        help="validate and print split counts without fitting or writing outputs")
    parser.add_argument("--permutations", type=int, default=1000)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo and (args.cycle_train or args.battery_summary):
        parser.error("--demo cannot be combined with input tables")
    if args.demo:
        cycle_train, summary = make_demo_data()
    elif args.cycle_train:
        cycle_train, summary = args.cycle_train, args.battery_summary
    else:
        raise SystemExit("Provide --cycle-train and optionally --battery-summary, or use --demo.")
    config = model_config(args)
    source = "synthetic_demo" if args.demo else "user_provided"
    try:
        pipeline = BatteryPipeline(config).load(cycle_train, summary)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.check_input:
        report = {"data_source": source, **pipeline.input_summary()}
        if config.q3_validation == "common":
            report["q3"] = {
                "validation_mode": config.q3_validation,
                "validation_start": config.validation_cut + 1,
                "validation_end": config.validation_end,
                "windows": pipeline.q3_window_summaries(),
            }
        elif args.q3_window is not None:
            report["q3"] = pipeline.q3_window_summary(args.q3_window)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    result_dir = pipeline.export(args.output_dir, data_source=source)
    manifest = json.loads((result_dir / "manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({"output_dir": str(result_dir), **manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
