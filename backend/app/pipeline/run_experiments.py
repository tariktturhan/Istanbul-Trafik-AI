"""Train and compare Experiment A (traffic-only) and B (traffic + weather).

Usage (from ``backend/``)::

    python -m app.pipeline.run_experiments --traffic data/raw/ibb_hourly_traffic.csv
    python -m app.pipeline.run_experiments --experiments A --no-ensemble
    python -m app.pipeline.run_experiments --synthetic          # smoke run without IBB data

Weather comes from ``settings.historical_weather_paths`` unless ``--weather``
is given; both sides are aligned to naive Europe/Istanbul hours (see
:mod:`app.pipeline.feature_engineering`). Results go to
``artifacts/benchmarks/run_<timestamp>/report.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from app.core.config import get_settings
from app.data.synthetic import make_synthetic_inputs
from app.pipeline.benchmark import MODEL_NAMES, BenchmarkConfig, BenchmarkHarness
from app.pipeline.feature_engineering import TrafficFeaturePipeline, load_historical_weather

IBB_COLUMNS = {
    "DATE_TIME": "timestamp",
    "LATITUDE": "latitude",
    "LONGITUDE": "longitude",
    "GEOHASH": "geohash",
    "MINIMUM_SPEED": "min_speed",
    "MAXIMUM_SPEED": "max_speed",
    "AVERAGE_SPEED": "avg_speed",
    "NUMBER_OF_VEHICLES": "vehicle_count",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traffic", type=Path, help="IBB hourly traffic CSV (default: settings.ibb_traffic_path)")
    parser.add_argument("--weather", type=Path, nargs="*", help="Open-Meteo archive CSV(s)")
    parser.add_argument("--synthetic", action="store_true", help="Use generated traffic/weather")
    parser.add_argument("--experiments", nargs="+", default=["A", "B"], help="A (traffic-only) and/or B (traffic+weather)")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--no-ensemble", action="store_true")
    parser.add_argument("--no-weather-lead", action="store_true", help="Causal B: drop realized target-hour weather")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    pipeline = TrafficFeaturePipeline(settings, include_weather_lead=not args.no_weather_lead)

    if args.synthetic:
        traffic, weather = make_synthetic_inputs(rush_hours=settings.rush_hours)
    else:
        path = args.traffic or settings.ibb_traffic_path
        traffic = pd.read_csv(path)
        traffic = traffic.rename(columns={k: v for k, v in IBB_COLUMNS.items() if k in traffic.columns})
        weather = load_historical_weather(args.weather, settings=settings, variables=pipeline.weather_variables)

    matrices = pipeline.build_experiment_matrices(traffic, weather)
    config = BenchmarkConfig(
        output_dir=args.output_dir,
        models=tuple(args.models),
        experiments=tuple(args.experiments),
        ensemble=not args.no_ensemble,
    )
    report = BenchmarkHarness(matrices, config=config, settings=settings).run()
    print(json.dumps(report.to_dict()["experiments"], indent=2, ensure_ascii=False, default=str))
    print(f"report: {report.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
