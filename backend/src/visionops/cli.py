"""CLI entrypoint for VisionOps Studio (worker & standalone extraction)."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from visionops.benchmarking.runner import run_benchmark, save_benchmark_report
from visionops.config import Settings
from visionops.core.video.extract import ExtractionConfig, extract_frames
from visionops.core.video.naming import NamingConfig
from visionops.jobs.worker import run_worker_loop


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="visionops", description="VisionOps Studio CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("worker", help="Run the durable background job worker")

    ext_p = sub.add_parser("extract", help="Run standalone video frame extraction")
    ext_p.add_argument("source", type=Path, help="Input video file")
    ext_p.add_argument("output", type=Path, help="Output directory")
    ext_p.add_argument("--mode", choices=["every_nth", "fps"], default="every_nth")
    ext_p.add_argument("--every-nth", type=int, default=10)
    ext_p.add_argument("--fps", type=float, default=2.0)
    ext_p.add_argument("--format", choices=["jpg", "png", "webp"], default="jpg")

    bench_p = sub.add_parser("benchmark", help="Run repeatable stage-by-stage extraction benchmark (VO-014)")
    bench_p.add_argument("source", type=Path, help="Input video file")
    bench_p.add_argument("--output-root", type=Path, default=Path("data/output"))
    bench_p.add_argument("--mode", choices=["every_nth", "fps"], default="every_nth")
    bench_p.add_argument("--every-nth", type=int, default=10)
    bench_p.add_argument("--fps", type=float, default=2.0)
    bench_p.add_argument("--warmup", type=int, default=1)
    bench_p.add_argument("--runs", type=int, default=3)
    bench_p.add_argument("--report", type=Path, default=Path("var/state/benchmarks/latest_benchmark.json"))

    args = parser.parse_args()
    if args.command == "worker":
        run_worker_loop(Settings())
    elif args.command == "extract":
        cfg = ExtractionConfig(
            mode=args.mode,
            every_nth=args.every_nth,
            target_fps=args.fps,
            naming=NamingConfig(image_format=args.format),
        )
        res = extract_frames(args.source, args.source.name, args.output, cfg)
        print(json.dumps(asdict(res), indent=2))
    elif args.command == "benchmark":
        cfg = ExtractionConfig(mode=args.mode, every_nth=args.every_nth, target_fps=args.fps)
        report = run_benchmark(
            source_path=args.source,
            output_root=args.output_root,
            config=cfg,
            warmup_runs=args.warmup,
            measured_runs=args.runs,
        )
        saved = save_benchmark_report(report, args.report)
        print(json.dumps({"saved_report": str(saved), "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
