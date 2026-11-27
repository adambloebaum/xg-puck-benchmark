from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".mplconfig").resolve()))

from xg_benchmark.app import serve_app
from xg_benchmark.config import load_config
from xg_benchmark.data import download_season_csvs, prepare_shots, save_prepared_data
from xg_benchmark.modeling import save_model_artifacts, score_shots, train_benchmark, tune_top_models
from xg_benchmark.reporting import render_report_figures, save_app_payload


def _load_prepared(config_path: str) -> tuple[object, pd.DataFrame]:
    config = load_config(config_path)
    shots = pd.read_parquet(config.paths.processed_dir / "shots.parquet")
    return config, shots


def cmd_data_download(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    paths = download_season_csvs(config)
    print(f"Downloaded or discovered {len(paths)} season files into {config.paths.raw_dir}")


def cmd_data_prepare(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    prepared = prepare_shots(config)
    output_path = save_prepared_data(prepared, config.paths.processed_dir)
    print(f"Prepared {prepared.metadata['rows']} shots -> {output_path}")


def cmd_train_benchmark(args: argparse.Namespace) -> None:
    config, shots = _load_prepared(args.config)
    artifacts, winner = train_benchmark(config, shots)
    overall_winner = save_model_artifacts(config, artifacts, winner, merge=False)
    print(f"Saved benchmark artifacts. Winner: {overall_winner}")


def cmd_tune_top(args: argparse.Namespace) -> None:
    config, shots = _load_prepared(args.config)
    artifacts, winner = tune_top_models(config, shots)
    overall_winner = save_model_artifacts(config, artifacts, winner, merge=True)
    print(f"Saved tuned artifacts (merged into benchmark). Winner: {overall_winner}")


def cmd_build_app_data(args: argparse.Namespace) -> None:
    config, shots = _load_prepared(args.config)
    scored = score_shots(config, shots)
    scored.to_parquet(config.paths.processed_dir / "shots_scored.parquet", index=False)
    save_app_payload(config, scored)
    print(f"Saved app payload to {config.paths.artifacts_dir / 'app'}")


def cmd_render_report_figures(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    scored = pd.read_parquet(config.paths.processed_dir / "shots_scored.parquet")
    render_report_figures(config, scored)
    print(f"Saved figures to {config.paths.figures_dir}")


def cmd_app(args: argparse.Namespace) -> None:
    serve_app(load_config(args.config))


def main() -> None:
    parser = argparse.ArgumentParser(description="NHL xG benchmark CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, func in {
        "data-download": cmd_data_download,
        "data-prepare": cmd_data_prepare,
        "train-benchmark": cmd_train_benchmark,
        "tune-top": cmd_tune_top,
        "build-app-data": cmd_build_app_data,
        "render-report-figures": cmd_render_report_figures,
        "app": cmd_app,
    }.items():
        sub = subparsers.add_parser(name)
        sub.add_argument("--config", default="configs/default.toml")
        sub.set_defaults(func=func)

    args = parser.parse_args()
    args.func(args)
