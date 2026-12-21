#!/usr/bin/env python3
"""Orchestrate the five stages of the log-anomaly detection pipeline.

Usage (from the repository root):
    python src/main.py --stage all

Stages: prepare -> train -> evaluate -> explain.
Everything is seeded and documented in README.md for reproducibility.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.config import Config
else:
    from .config import Config


def _stage(module_name: str):
    """Import a stage lazily so 'prepare' works without torch/sklearn installed."""
    package = "src" if __package__ in (None, "") else __package__
    return __import__(f"{package}.{module_name}", fromlist=["*"])


def build_config(args: argparse.Namespace) -> Config:
    """Translate CLI overrides into a Config object."""
    numeric = [
        "seed", "window_size", "stride", "epochs", "batch_size", "lr",
        "threshold_quantile", "max_explanations",
    ]
    overrides = {
        key: getattr(args, key) for key in numeric if getattr(args, key) is not None
    }
    if getattr(args, "label_file", None):
        overrides["label_file"] = Path(args.label_file)
    if getattr(args, "template_file", None):
        overrides["template_file"] = Path(args.template_file)
    if args.data:
        overrides["data_file"] = Path(args.data)
    if args.output:
        overrides["output_dir"] = Path(args.output)
    if args.model:
        overrides["model_type"] = args.model
    if args.device:
        overrides["device"] = args.device
    if args.split:
        overrides["split_strategy"] = args.split
    if getattr(args, "truncate_mode", None):
        overrides["truncate_mode"] = args.truncate_mode
    if getattr(args, "max_train_windows", None) is not None:
        overrides["max_train_windows"] = args.max_train_windows
    if args.ollama_model:
        overrides["ollama_model"] = args.ollama_model
    return Config(**overrides)


def main(argv: List[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "prepare", "train", "evaluate", "explain"],
    )
    parser.add_argument("--data", help="Path to Event_traces.csv (HDFS_v1)")
    parser.add_argument("--label-file", dest="label_file", help="Path to anomaly_label.csv")
    parser.add_argument("--template-file", dest="template_file", help="Path to HDFS.log_templates.csv")
    parser.add_argument("--max-train-windows", dest="max_train_windows", type=int,
                        help="Cap normal training blocks (CPU-friendly; default: all)")
    parser.add_argument("--truncate-mode", dest="truncate_mode", choices=["first", "last"])
    parser.add_argument("--output", help="Output directory (default: outputs/)")
    parser.add_argument("--model", choices=["autoencoder", "lstm"])
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--split", choices=["random", "chronological"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--window-size", dest="window_size", type=int)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", dest="batch_size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--threshold-quantile", dest="threshold_quantile", type=float)
    parser.add_argument("--ollama-model", dest="ollama_model")
    parser.add_argument("--max-explanations", "--max-explain", dest="max_explanations", type=int,
                        help="Cap the number of LLM explanations (default: 3)")
    args = parser.parse_args(argv)

    cfg = build_config(args)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in {"all", "prepare"}:
        _stage("data_loader").prepare(cfg)
    if args.stage in {"all", "train"}:
        _stage("train").train(cfg)
    if args.stage in {"all", "evaluate"}:
        _stage("evaluate").evaluate(cfg)
    if args.stage in {"all", "explain"}:
        _stage("explain").explain(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
