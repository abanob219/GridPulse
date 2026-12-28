"""Command-line interface for deterministic benchmarks and an offline demo."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import run_experiment, run_multiseed
from .series import Scenario


def main() -> None:
    parser = argparse.ArgumentParser(prog="gridpulse", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("benchmark", help="train, calibrate, evaluate and save artifacts")
    bench.add_argument("--days", type=int, default=365)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--anomaly-rate", type=float, default=.006)
    bench.add_argument("--out", type=Path, default=Path("artifacts"))
    bench.add_argument("--save-series", action="store_true", help="also export the generated full series")
    stress = sub.add_parser("stress", help="repeat a fixed protocol across independent synthetic seeds")
    stress.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 99])
    stress.add_argument("--days", type=int, default=365)
    stress.add_argument("--anomaly-rate", type=float, default=.006)
    stress.add_argument("--out", type=Path, default=Path("artifacts"))
    serve = sub.add_parser("serve", help="run dashboard/API on localhost")
    serve.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn
        uvicorn.run("gridpulse.api:app", host="127.0.0.1", port=args.port)
        return
    if args.command == "stress":
        report = run_multiseed(args.seeds, args.days, args.anomaly_rate)
        args.out.mkdir(exist_ok=True, parents=True)
        path = args.out / "multiseed_report.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    result = run_experiment(Scenario(args.days, args.seed, args.anomaly_rate))
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "report.json").write_text(json.dumps(result.report, indent=2) + "\n", encoding="utf-8")
    (args.out / "sample_day.json").write_text(
        json.dumps(result.day(result.default_date), indent=2) + "\n", encoding="utf-8"
    )
    if args.save_series:
        result.observations.to_csv(args.out / "synthetic_series.csv")
        result.scored.to_csv(args.out / "holdout_scored.csv")
    m = result.report
    print(json.dumps({
        "test_hours": m["protocol"]["split"]["test"]["hours"],
        "forecast_mae_mw": m["forecast_metrics_all"]["boosted_model"]["mae_mw"],
        "reference_baseline": m["best_naive_baseline"],
        "improvement_pct": m["relative_mae_improvement_vs_best_naive_pct"],
        "coverage": m["intervals"]["observed_test_coverage"],
        "anomaly_detection": m["anomaly_detection"],
        "artifacts": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
