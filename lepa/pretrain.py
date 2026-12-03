"""Stage-I node-context compatibility pretraining with SWA."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import DataHelper, adjacency_to_edge_index, load_graph, preprocess_features
from .model import GraphConvModel
from .utils import auc_ap, init_random_state


def _device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(device_name)


def _train_epoch(model, features, edge_index, loader, optimizer,
                 negative_samples: int, device: torch.device) -> float:
    criterion = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor([negative_samples], device=device),
    )
    model.train()
    losses = []
    for sample in tqdm(loader, desc="Stage-I train", leave=False):
        center = sample["s_n"].to(device)
        context = sample["t_n"].to(device)
        logits, _, _ = model(features, edge_index, center, context)
        batch_size = center.shape[0]
        labels = torch.cat(
            [torch.ones(batch_size), torch.zeros(batch_size * negative_samples)]
        ).view(-1, 1).to(device)
        loss = criterion(logits, labels).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def score_nodes(model, features, edge_index, dataset, num_nodes: int,
                rounds: int, batch_size: int, device: torch.device) -> np.ndarray:
    scores = torch.zeros(num_nodes, rounds, device=device)
    model.eval()
    with torch.no_grad():
        for round_index in tqdm(range(rounds), desc="Stage-I scoring"):
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            for sample in loader:
                center = sample["s_n"].to(device)
                context = sample["t_n"].to(device)
                logits, _, _ = model(features, edge_index, center, context)
                probabilities = torch.sigmoid(logits.squeeze())
                size = center.shape[0]
                scores[center, round_index] = -(
                    probabilities[:size] - probabilities[size:]
                )
    return scores.mean(dim=1).detach().cpu().numpy()


def run(args, config) -> dict:
    """Train one Stage-I backbone and persist checkpoint, scores, and manifest."""
    init_random_state(args.seed)
    device = _device(args.device)
    dataset_name = config["dataset"]["name"]
    pretrain = config["pretrain"]
    scoring = config["scoring"]

    adjacency, features_sparse, _, labels = load_graph(dataset_name, args.data_root)
    features_numpy, _ = preprocess_features(features_sparse)
    features = torch.tensor(features_numpy, dtype=torch.float32, device=device)
    edge_index = adjacency_to_edge_index(adjacency, device)
    num_nodes, input_dim = features.shape

    sampling_args = SimpleNamespace(walk_length=int(scoring["walk_length"]))
    context_dataset = DataHelper(edge_index.cpu(), num_nodes, sampling_args)
    loader = DataLoader(
        context_dataset,
        batch_size=int(pretrain["batch_size"]),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = GraphConvModel(
        input_dim,
        int(pretrain["embedding_dim"]),
        int(pretrain["embedding_dim"]),
        dropout=float(pretrain["dropout"]),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(pretrain["learning_rate"]),
        weight_decay=float(pretrain["weight_decay"]),
    )

    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    epochs = int(pretrain["epochs"])
    swa_start = int(epochs * (1.0 - float(pretrain["swa_fraction"])))
    best_loss = float("inf")
    best_state = None
    swa_state = None
    swa_count = 0

    for epoch in range(epochs):
        loss = _train_epoch(
            model, features, edge_index, loader, optimizer,
            int(scoring["negative_samples"]), device,
        )
        if loss < best_loss:
            best_loss = loss
            best_state = copy.deepcopy(model.state_dict())
        if epoch >= swa_start:
            current = model.state_dict()
            if swa_state is None:
                swa_state = {name: value.detach().clone().float()
                             for name, value in current.items()}
            else:
                for name in swa_state:
                    swa_state[name].add_(current[name].detach().float())
            swa_count += 1
        print(f"[pretrain {epoch + 1:03d}/{epochs:03d}] loss={loss:.6f}")

    if swa_state is not None and swa_count:
        averaged = {name: value / swa_count for name, value in swa_state.items()}
        model.load_state_dict(averaged)
        selected = "swa"
    else:
        model.load_state_dict(best_state)
        selected = "best_training_loss"
    torch.save(model.state_dict(), checkpoint)

    init_random_state(args.seed + 424242)
    scores = score_nodes(
        model, features, edge_index, context_dataset, num_nodes,
        int(scoring["rounds"]),
        int(pretrain["batch_size"]) * int(scoring["batch_multiplier"]),
        device,
    )
    score_path = checkpoint.with_suffix(".scores.npy")
    np.save(score_path, scores.astype(np.float32))
    auc, ap = auc_ap(labels, scores)
    result = {
        "dataset": dataset_name,
        "seed": args.seed,
        "checkpoint": str(checkpoint),
        "score_file": str(score_path),
        "selection": selected,
        "swa_start_epoch": swa_start,
        "swa_snapshots": swa_count,
        "best_training_loss": best_loss,
        "auc": auc,
        "ap": ap,
        "configuration": config,
    }
    manifest_path = checkpoint.with_suffix(".json")
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[Stage-I] AUC={auc:.4f} AP={ap:.4f}")
    print(f"[saved] {checkpoint}")
    return result
