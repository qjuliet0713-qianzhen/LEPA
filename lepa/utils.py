"""Small deterministic and metric utilities shared by release modules."""

from __future__ import annotations

import random

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def init_random_state(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def auc_ap(labels, scores):
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    return (
        float(roc_auc_score(labels, scores) * 100.0),
        float(average_precision_score(labels, scores) * 100.0),
    )
