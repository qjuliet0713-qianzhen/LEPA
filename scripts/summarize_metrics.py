#!/usr/bin/env python3
"""Aggregate per-seed evaluation JSON files with sample standard deviation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in args.metrics]
    if len(rows) < 2:
        raise ValueError("At least two seed files are required for sample std.")
    datasets = {row["dataset"] for row in rows}
    if len(datasets) != 1:
        raise ValueError(f"Metrics mix multiple datasets: {sorted(datasets)}")
    auc = np.asarray([row["auc"] for row in rows], dtype=np.float64)
    ap = np.asarray([row["ap"] for row in rows], dtype=np.float64)
    result = {
        "dataset": datasets.pop(),
        "runs": len(rows),
        "auc_mean": float(auc.mean()),
        "auc_sample_std": float(auc.std(ddof=1)),
        "ap_mean": float(ap.mean()),
        "ap_sample_std": float(ap.std(ddof=1)),
        "inputs": [str(path) for path in args.metrics],
    }
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

