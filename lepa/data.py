"""Data loading and stochastic node-context sampling used by LEPA."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset


class NodeContextDataset(Dataset):
    """Sample a center node and a random-walk-with-restart context."""

    def __init__(self, edge_index: torch.Tensor, num_nodes: int, args,
                 directed: bool = False) -> None:
        self.args = args
        self.node_ids = list(range(num_nodes))
        self.neighbors = [[] for _ in range(num_nodes)]
        for index in range(edge_index.shape[1]):
            src = int(edge_index[0, index])
            dst = int(edge_index[1, index])
            self.neighbors[src].append(dst)
            if not directed:
                self.neighbors[dst].append(src)

    def __len__(self) -> int:
        return len(self.node_ids)

    def __getitem__(self, index: int):
        center = self.node_ids[index]
        context = self.random_walk_with_restart(center, self.args.walk_length, 0.2)
        return {
            "s_n": torch.tensor(center, dtype=torch.long),
            "t_n": torch.tensor(context, dtype=torch.long),
        }

    def random_walk_with_restart(self, start_node: int, walk_length: int,
                                 restart_prob: float):
        walk = [start_node]
        while len(walk) < walk_length:
            current = walk[-1]
            if not self.neighbors[current] or np.random.rand() < restart_prob:
                walk.append(start_node)
            else:
                walk.append(int(np.random.choice(self.neighbors[current])))
        return walk


# Compatibility name used by the alignment engine.
DataHelper = NodeContextDataset


def load_graph(dataset: str, data_root: str | Path, include_labels: bool = True):
    """Load graph features and optionally extract evaluation-only labels."""
    path = Path(data_root) / dataset / f"{dataset}.mat"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing dataset file: {path}. See the Data layout in README.md."
        )
    payload = sio.loadmat(path)
    label = None
    if include_labels:
        label = payload["Label"] if "Label" in payload else payload["gnd"]
    attr = payload["Attributes"] if "Attributes" in payload else payload["X"]
    network = payload["Network"] if "Network" in payload else payload["A"]
    return (
        sp.csr_matrix(network),
        sp.lil_matrix(attr),
        None,
        None if label is None else np.squeeze(np.asarray(label)),
    )


def load_texts(dataset: str, data_root: str | Path) -> Dict[int, str]:
    path = Path(data_root) / dataset / f"{dataset}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing node-text file: {path}")
    texts: Dict[int, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            texts[int(row["node_id"])] = row["text"].strip()
    return texts


def preprocess_features(features: sp.spmatrix) -> Tuple[np.ndarray, sp.spmatrix]:
    rowsum = np.asarray(features.sum(1)).reshape(-1)
    inv = np.power(rowsum, -1, where=rowsum != 0)
    inv[rowsum == 0] = 0.0
    normalized = sp.diags(inv).dot(features)
    return np.asarray(normalized.todense()), normalized


def adjacency_to_edge_index(adj: sp.spmatrix, device: torch.device) -> torch.Tensor:
    """Convert a SciPy adjacency matrix to a bidirectional edge index."""
    adjacency = sp.csr_matrix(adj)
    adjacency = adjacency.maximum(adjacency.T).tocoo()
    indices = np.vstack((adjacency.row, adjacency.col)).astype(np.int64)
    return torch.as_tensor(indices, dtype=torch.long, device=device)
