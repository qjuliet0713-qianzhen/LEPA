"""Label-isolated evaluation of saved LEPA anomaly scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.io as sio

from .utils import auc_ap


def run(args, config) -> dict:
    dataset = config["dataset"]["name"]
    mat_path = Path(args.data_root) / dataset / f"{dataset}.mat"
    score_path = Path(args.score_file)
    if not mat_path.is_file():
        raise FileNotFoundError(f"Missing benchmark labels: {mat_path}")
    if not score_path.is_file():
        raise FileNotFoundError(f"Missing score file: {score_path}")

    payload = sio.loadmat(mat_path)
    labels = payload["Label"] if "Label" in payload else payload["gnd"]
    labels = np.asarray(labels).reshape(-1)
    scores = np.load(score_path).reshape(-1)
    if scores.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Score length {scores.shape[0]} does not match labels {labels.shape[0]}."
        )
    auc, ap = auc_ap(labels, scores)
    result = {
        "dataset": dataset,
        "num_nodes": int(labels.size),
        "score_file": str(score_path),
        "auc": auc,
        "ap": ap,
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result

