"""Iterative real-LLM ranking alignment pipeline.

This top-level entry point connects the full workflow used in the real LLM
experiments:

1. Choose seed nodes from a current backbone.
2. Build pairwise LLM requests.
3. Call an OpenAI-compatible LLM endpoint.
4. Convert A/B/tie judgments into weighted ranking constraints.
5. Propagate constraints with current GNN embeddings.
6. Fine-tune the main model for a short inner loop and keep only the best
   checkpoint for each outer cycle.

Ground-truth labels are never loaded by this module. Final metrics are computed
only by the separate :mod:`lepa.evaluate` command.
"""

import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .data import (
    DataHelper,
    adjacency_to_edge_index,
    load_graph,
    preprocess_features,
)
from .acquisition import prepare_requests, select_seed_nodes
from .llm_client import (
    call_llm,
    default_cycle_paths,
    validate_complete_responses,
    write_jsonl,
)
from .model import GraphConvModel, freeze_backbone
from .preferences import (
    build_normal_anchor_pairset,
    build_normal_anchor_pool,
    build_real_llm_pairset,
    compute_pref_feature,
    propagate_pairs,
)
from .utils import init_random_state


def set_seed(seed):
    init_random_state(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def enable_strict_determinism():
    """Make identical alignment seeds reproduce the same optimization path."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def write_cycle_summary(args, cycle_records):
    """Write compact run summaries without depending on experiment-only helpers."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.dataset}_alignment_summary.json"
    md_path = out_dir / f"{args.dataset}_alignment_summary.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(cycle_records, f, ensure_ascii=False, indent=2)

    lines = [
        f"# {args.dataset} LEPA Alignment",
        "",
        "| cycle | direct | propagated | anchors | selected epoch | objective | rank agreement | aligned weight |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cycle_records:
        train = row["train"]
        lines.append(
            "| {cycle} | {llm_pairs} | {propagated_pairs} | {anchor_pairs} | "
            "{best_epoch} | {objective:.6f} | {rho:.4f} | {alpha:.4f} |".format(
                cycle=row["cycle"],
                llm_pairs=row["llm_pairs"],
                propagated_pairs=row["propagated_pairs"],
                anchor_pairs=row["anchor_pairs"],
                best_epoch=train["best_epoch"],
                objective=train["best_objective"],
                rho=train["rank_agreement"],
                alpha=train["aligned_weight"],
            )
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_run_manifest(args):
    """Persist the exact non-secret configuration and checkpoint identity."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = {}
    for name, raw_path in (("input", args.checkpoint),):
        path = Path(raw_path)
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        checkpoints[name] = {
            "path": str(path),
            "sha256": digest.hexdigest(),
            "bytes": path.stat().st_size,
        }
    manifest = {
        "arguments": vars(args),
        "checkpoints": checkpoints,
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def compute_scores(args, model, features, edge_index, data_helper, device, nb_nodes, rounds):
    multi = torch.zeros(nb_nodes, rounds, device=device)
    model.eval()
    with torch.no_grad():
        for j in tqdm(range(rounds), desc="Score rounds", leave=True):
            loader = DataLoader(
                data_helper,
                batch_size=args.batch_size * max(args.score_batch_multiplier, 1),
                shuffle=True,
                num_workers=args.num_workers,
            )
            for sample in tqdm(loader, desc=f"Round {j}", leave=True):
                s_n = sample["s_n"].to(device)
                t_n = sample["t_n"].to(device)
                ret, _, _ = model(features, edge_index, s_n, t_n)
                ret = torch.sigmoid(torch.squeeze(ret))
                ano = -(ret[: s_n.shape[0]] - ret[s_n.shape[0] :])
                multi[s_n, j] = ano
    return torch.mean(multi, dim=1).detach().cpu().numpy()


def minmax(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def get_embeddings(model, features, edge_index):
    model.eval()
    with torch.no_grad():
        z = model.encode(features, edge_index)
        z = F.normalize(z, p=2, dim=1)
    return z.detach().cpu().numpy()


def node_rank_score(model, features, z_graph, node_idx):
    """Differentiable anomaly surrogate: lower compatibility means higher anomaly."""
    h = model.linear1(features[node_idx])
    h = model.act(model.linear2(h))
    c = z_graph[node_idx]
    logit_1 = model.disc.f_k(h, c).squeeze(-1)
    logit_2 = model.disc.f_k(c, h).squeeze(-1)
    
    return -0.5 * (logit_1 + logit_2)


def ranking_loss(model, features, z_graph, pairset, device, args):
    """Confidence-weighted pairwise softplus ranking loss."""
    num_pairs = pairset.pairs.shape[0]
    if num_pairs == 0:
        return torch.tensor(0.0, device=device)
    take = min(args.rank_batch_size, num_pairs)
    probabilities = pairset.weights.astype(np.float64)
    probabilities /= max(probabilities.sum(), 1e-12)
    indices = np.random.choice(
        num_pairs, size=take, replace=False, p=probabilities
    )
    pair_batch = torch.as_tensor(
        pairset.pairs[indices], dtype=torch.long, device=device
    )
    weights = torch.as_tensor(
        pairset.weights[indices], dtype=torch.float32, device=device
    )
    preferred, non_preferred = pair_batch[:, 0], pair_batch[:, 1]
    score_preferred = node_rank_score(model, features, z_graph, preferred)
    score_non_preferred = node_rank_score(model, features, z_graph, non_preferred)
    loss = F.softplus(
        args.margin - (score_preferred - score_non_preferred)
    )
    return torch.mean(loss * weights)


def train_one_epoch(
    args,
    model,
    features,
    edge_index,
    data_helper,
    real_pairset,
    prop_pairset,
    anchor_pairset,
    device,
    optimizer,
):
    """Optimize the contrastive and three preference-source objectives."""
    criterion = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor([args.negsamp_ratio], device=device),
    )
    model.train()
    loader = DataLoader(
        data_helper,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    loss_history = {
        "contrast_loss": [],
        "llm_rank_loss": [],
        "prop_rank_loss": [],
        "anchor_rank_loss": [],
        "total_loss": [],
    }
    for batch_index, sample in enumerate(
        tqdm(loader, desc="Alignment train", leave=True)
    ):
        center = sample["s_n"].to(device)
        context = sample["t_n"].to(device)
        logits, _, _ = model(features, edge_index, center, context)
        batch_size = center.shape[0]
        targets = torch.cat(
            [
                torch.ones(batch_size),
                torch.zeros(batch_size * args.negsamp_ratio),
            ]
        ).view(-1, 1).to(device)
        contrast_loss = criterion(logits, targets).mean()

        direct_loss = torch.tensor(0.0, device=device)
        propagated_loss = torch.tensor(0.0, device=device)
        anchor_loss = torch.tensor(0.0, device=device)
        if batch_index < args.rank_steps_per_epoch:
            graph_embedding = model.encode(features, edge_index)
            direct_loss = ranking_loss(
                model, features, graph_embedding, real_pairset, device, args
            )
            propagated_loss = ranking_loss(
                model, features, graph_embedding, prop_pairset, device, args
            )
            anchor_loss = ranking_loss(
                model, features, graph_embedding, anchor_pairset, device, args
            )
        total_loss = (
            args.contrast_lambda * contrast_loss
            + args.llm_rank_lambda * direct_loss
            + args.prop_rank_lambda * propagated_loss
            + args.anchor_rank_lambda * anchor_loss
        )
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        for key, value in (
            ("contrast_loss", contrast_loss),
            ("llm_rank_loss", direct_loss),
            ("prop_rank_loss", propagated_loss),
            ("anchor_rank_loss", anchor_loss),
            ("total_loss", total_loss),
        ):
            loss_history[key].append(float(value.detach().cpu()))
    result = {key: float(np.mean(values)) for key, values in loss_history.items()}
    result["rank_loss"] = float(
        args.llm_rank_lambda * result["llm_rank_loss"]
        + args.prop_rank_lambda * result["prop_rank_loss"]
        + args.anchor_rank_lambda * result["anchor_rank_loss"]
    )
    return result


def evaluate_total_loss(
    args,
    model,
    features,
    edge_index,
    data_helper,
    real_pairset,
    prop_pairset,
    anchor_pairset,
    device,
):
    """Evaluate the label-free alignment objective before optimization."""
    criterion = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor([args.negsamp_ratio], device=device),
    )
    model.eval()
    loader = DataLoader(
        data_helper,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    contrast_losses = []
    with torch.no_grad():
        for sample in loader:
            center = sample["s_n"].to(device)
            context = sample["t_n"].to(device)
            logits, _, _ = model(features, edge_index, center, context)
            batch_size = center.shape[0]
            targets = torch.cat(
                [
                    torch.ones(batch_size),
                    torch.zeros(batch_size * args.negsamp_ratio),
                ]
            ).view(-1, 1).to(device)
            contrast_losses.append(float(criterion(logits, targets).mean().cpu()))
        graph_embedding = model.encode(features, edge_index)
        direct = float(
            ranking_loss(
                model, features, graph_embedding, real_pairset, device, args
            ).cpu()
        )
        propagated = float(
            ranking_loss(
                model, features, graph_embedding, prop_pairset, device, args
            ).cpu()
        )
        anchor = float(
            ranking_loss(
                model, features, graph_embedding, anchor_pairset, device, args
            ).cpu()
        )
    return float(
        args.contrast_lambda * np.mean(contrast_losses)
        + args.llm_rank_lambda * direct
        + args.prop_rank_lambda * propagated
        + args.anchor_rank_lambda * anchor
    )


def short_train_keep_best(
    args,
    model,
    features,
    edge_index,
    data_helper,
    real_pairset,
    prop_pairset,
    anchor_pairset,
    device,
    nb_nodes,
    cycle_index,
    reference_state=None,
    reference_score=None,
):
    """Optimize only the fusion module and select without anomaly labels."""
    if model.fusion is None:
        raise ValueError("LEPA alignment requires context-deviation fusion.")
    trainable_count = freeze_backbone(model)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    print(
        f"[alignment] trainable={trainable_count} "
        f"frozen={sum(p.numel() for p in model.parameters() if not p.requires_grad)}"
    )
    optimizer = torch.optim.Adam(
        trainable, lr=args.lr, weight_decay=args.weight_decay
    )
    initial_state = copy.deepcopy(model.state_dict())
    initial_objective = evaluate_total_loss(
        args,
        model,
        features,
        edge_index,
        data_helper,
        real_pairset,
        prop_pairset,
        anchor_pairset,
        device,
    )
    best_state = initial_state
    best_objective = initial_objective
    best_contrast = None
    best_epoch = -1
    history = []
    print(f"[cycle {cycle_index}] initial_objective={initial_objective:.6f}")

    for epoch in tqdm(
        range(args.inner_epochs), desc=f"Cycle {cycle_index} alignment", leave=True
    ):
        losses = train_one_epoch(
            args,
            model,
            features,
            edge_index,
            data_helper,
            real_pairset,
            prop_pairset,
            anchor_pairset,
            device,
            optimizer,
        )
        objective = losses["total_loss"]
        objective_improved = objective < best_objective
        contrast_guard_pass = (
            best_contrast is None
            or losses["contrast_loss"]
            <= best_contrast * (1.0 + args.contrast_guard_tolerance)
        )
        selected = objective_improved and contrast_guard_pass
        if selected:
            best_objective = objective
            best_contrast = losses["contrast_loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        record = {
            "epoch": epoch,
            **losses,
            "label_free_objective": objective,
            "contrast_guard_pass": contrast_guard_pass,
            "selected_checkpoint": selected,
        }
        history.append(record)
        print(
            f"[cycle {cycle_index} epoch {epoch:02d}] "
            f"contrast={losses['contrast_loss']:.6f} "
            f"direct={losses['llm_rank_loss']:.6f} "
            f"propagated={losses['prop_rank_loss']:.6f} "
            f"anchor={losses['anchor_rank_loss']:.6f} "
            f"objective={objective:.6f} "
            f"guard={'pass' if contrast_guard_pass else 'reject'} "
            f"selected={'yes' if selected else 'no'}"
        )

    reverted = best_epoch < 0
    model.load_state_dict(best_state)
    checkpoint_path = (
        Path(args.output_dir)
        / "checkpoints"
        / f"{args.dataset}_cycle_{cycle_index:02d}_best.pt"
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)

    def normalize(values):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        return (values - values.min()) / (np.ptp(values) + 1e-9)

    score_seed = args.seed + 424242
    if reference_score is None:
        backbone = copy.deepcopy(model)
        if reference_state is None:
            reference_state = initial_state
        backbone.load_state_dict(reference_state)
        backbone.eval()
        set_seed(score_seed)
        backbone_score = compute_scores(
            args,
            backbone,
            features,
            edge_index,
            data_helper,
            device,
            nb_nodes,
            args.score_rounds,
        )
    else:
        backbone_score = np.asarray(reference_score, dtype=np.float64)
    set_seed(score_seed)
    aligned_score = compute_scores(
        args,
        model,
        features,
        edge_index,
        data_helper,
        device,
        nb_nodes,
        args.score_rounds,
    )
    normalized_backbone = normalize(backbone_score)
    normalized_aligned = normalize(aligned_score)
    backbone_rank = np.argsort(
        np.argsort(normalized_backbone, kind="stable"), kind="stable"
    )
    aligned_rank = np.argsort(
        np.argsort(normalized_aligned, kind="stable"), kind="stable"
    )
    rank_agreement = float(np.corrcoef(backbone_rank, aligned_rank)[0, 1])
    aligned_weight = float(
        np.clip(
            (rank_agreement - args.rank_agreement_threshold)
            / (1.0 - args.rank_agreement_threshold),
            0.0,
            args.adaptive_aligned_weight_cap,
        )
    )
    final_score = (
        (1.0 - aligned_weight) * normalized_backbone
        + aligned_weight * normalized_aligned
    )

    score_directory = Path(args.output_dir) / "checkpoints"
    np.save(
        score_directory / f"{args.dataset}_cycle_{cycle_index:02d}_backbone_score.npy",
        normalized_backbone.astype(np.float32),
    )
    np.save(
        score_directory / f"{args.dataset}_cycle_{cycle_index:02d}_aligned_score.npy",
        normalized_aligned.astype(np.float32),
    )
    final_score_path = (
        score_directory / f"{args.dataset}_cycle_{cycle_index:02d}_final_score.npy"
    )
    np.save(final_score_path, final_score.astype(np.float32))

    frozen_deltas = []
    if reference_state is not None:
        current_state = model.state_dict()
        for name, reference_value in reference_state.items():
            if name.startswith("fusion.") or name not in current_state:
                continue
            frozen_deltas.append(
                float(
                    torch.max(
                        torch.abs(
                            current_state[name].detach().cpu()
                            - reference_value.detach().cpu()
                        )
                    )
                )
            )
    diagnostics = {
        "frozen_parameter_max_abs_delta": max(frozen_deltas, default=0.0),
        "fusion_alpha": float(model.fusion.alpha.detach().cpu().item()),
    }
    with torch.no_grad():
        modulation = 2.0 * torch.sigmoid(
            model.fusion.m2_phi(model._pref.to(device))
        ).detach().cpu()
    diagnostics.update(
        {
            "deviation_modulation_mean": float(modulation.mean()),
            "deviation_modulation_std": float(modulation.std(unbiased=False)),
            "deviation_modulation_min": float(modulation.min()),
            "deviation_modulation_max": float(modulation.max()),
        }
    )
    print(
        f"[cycle {cycle_index}] selected_epoch={best_epoch} "
        f"reverted={'yes' if reverted else 'no'} "
        f"rho={rank_agreement:.4f} aligned_weight={aligned_weight:.4f}"
    )
    return {
        "cycle": cycle_index,
        "checkpoint": str(checkpoint_path),
        "final_score_file": str(final_score_path),
        "checkpoint_selection_metric": "label_free_objective",
        "initial_objective": initial_objective,
        "best_objective": best_objective,
        "best_epoch": best_epoch,
        "reverted": reverted,
        "rank_agreement": rank_agreement,
        "aligned_weight": aligned_weight,
        "adapter_diagnostics": diagnostics,
        "history": history,
    }


def load_seed_state(args, pi_current=None, z_current=None):
    if pi_current is None:
        raise RuntimeError("Current scores are required for graph-aware acquisition.")
    return select_seed_nodes(args, pi_current, z_current), pi_current


def build_model(args, ft_size, device, checkpoint_path=None):
    model = GraphConvModel(
        ft_size, args.embedding_dim, args.embedding_dim,
        fusion_mode=args.fusion_mode,
        pref_dim=args.pref_dim,
    ).to(device)
    raw_ckpt = torch.load(
        args.checkpoint if checkpoint_path is None else checkpoint_path,
        map_location=device,
    )
    model_keys = set(model.state_dict().keys())
    filtered = {k: v for k, v in raw_ckpt.items() if k in model_keys}
    model.load_state_dict(filtered, strict=False)
    return model


def run(args):
    """Execute one configured LEPA alignment workflow."""
    if args.strict_deterministic:
        enable_strict_determinism()
    set_seed(args.seed)
    # Calling the API only consumes the JSONL produced by ``prepare``.  Keep
    # it independent from graph/model initialization so a call neither
    # recomputes scores nor requires seed-selection state.
    if args.mode == "call":
        call_llm(args, args.cycle_start)
        return
    if args.mode in {"train", "run"}:
        write_run_manifest(args)
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        device = torch.device(args.device)
    print(f"[device] {device}")

    adj, features_sp, _, _ = load_graph(
        args.dataset, args.data_root, include_labels=False
    )
    features_np, _ = preprocess_features(features_sp)
    features = torch.FloatTensor(features_np).to(device)
    nb_nodes, ft_size = features_np.shape
    edge_index = adjacency_to_edge_index(adj, device)
    data_helper = DataHelper(edge_index.cpu(), nb_nodes, args)
    model = build_model(args, ft_size, device)
    reference_state = None
    reference_score = None
    cycle_records = []
    if args.mode in {"train", "run"}:
        reference_state = copy.deepcopy(model.state_dict())

    if args.mode == "prepare":
        score_cache = Path(args.score_cache) if args.score_cache else None
        if score_cache is not None and score_cache.exists():
            score = np.load(score_cache)
            if score.shape[0] != nb_nodes:
                raise ValueError(
                    f"score cache has {score.shape[0]} nodes, expected {nb_nodes}: {score_cache}"
                )
            print(f"[score-cache] loaded {score_cache}")
        else:
            score = compute_scores(
                args, model, features, edge_index, data_helper, device,
                nb_nodes, args.score_rounds,
            )
            if score_cache is not None:
                score_cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(score_cache, score.astype(np.float32))
                print(f"[score-cache] saved {score_cache}")
        pi = minmax(score)
        z = get_embeddings(model, features, edge_index)
        seeds, pi_for_pairs = load_seed_state(args, pi, z)
        prepare_requests(
            args,
            args.cycle_start,
            seeds,
            pi_for_pairs,
            adj,
        )
        return
    cycle_stop = args.cycle_start + args.outer_cycles
    for cycle in tqdm(
        range(args.cycle_start, cycle_stop), desc="Outer cycles"
    ):
        print(
            f"\n========== outer cycle {cycle} "
            f"({cycle - args.cycle_start + 1}/{args.outer_cycles}) =========="
        )

        score_cache = Path(args.score_cache) if args.score_cache else None
        if score_cache is not None and score_cache.exists():
            score = np.load(score_cache)
            if score.shape[0] != nb_nodes:
                raise ValueError(
                    f"score cache has {score.shape[0]} nodes, expected {nb_nodes}: {score_cache}"
                )
            print(f"[score-cache] loaded {score_cache}")
        elif reference_score is None and cycle == args.cycle_start:
            set_seed(args.seed + 424242)
            score = compute_scores(
                args, model, features, edge_index, data_helper, device,
                nb_nodes, args.score_rounds,
            )
            reference_score = np.asarray(score, dtype=np.float64).copy()
        else:
            score = compute_scores(
                args, model, features, edge_index, data_helper, device,
                nb_nodes, args.score_rounds,
            )
            if score_cache is not None:
                score_cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(score_cache, score.astype(np.float32))
                print(f"[score-cache] saved {score_cache}")
        if reference_score is None:
            reference_score = np.asarray(score, dtype=np.float64).copy()
        pi_current = minmax(score)
        z = get_embeddings(model, features, edge_index)
        diagnostic_dir = (
            Path(args.output_dir) / f"cycle_{cycle:02d}" / "diagnostics"
        )
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        np.save(
            diagnostic_dir / "current_score.npy",
            np.asarray(score, dtype=np.float32),
        )
        np.save(
            diagnostic_dir / "current_embedding.npy", z.astype(np.float32)
        )
        reference_score_path = (
            Path(args.output_dir) / "reference_stage1_score.npy"
        )
        if not reference_score_path.exists():
            np.save(
                reference_score_path,
                np.asarray(reference_score, dtype=np.float32),
            )

        if args.mode == "run":
            seeds, pi_for_pairs = load_seed_state(args, pi_current, z)
            args.requests_file = ""
            args.responses_file = ""
            req_path = prepare_requests(args, cycle, seeds, pi_for_pairs, adj)
            resp_path = call_llm(args, cycle)
        else:
            req_path = Path(args.requests_file) if args.requests_file else default_cycle_paths(args, cycle)[0]
            resp_path = Path(args.responses_file) if args.responses_file else default_cycle_paths(args, cycle)[1]
            if args.require_complete_responses:
                validate_complete_responses(req_path, resp_path)

        real_pairset, llm_diag, used_records = build_real_llm_pairset(args, cycle)
        full_llm_pair_count = int(real_pairset.pairs.shape[0])
        used_path = Path(args.output_dir) / f"cycle_{cycle:02d}" / f"{args.dataset}_real_llm_used_pairs.jsonl"
        write_jsonl(used_path, used_records)

        normal_anchors = build_normal_anchor_pool(pi_current, adj, args)

        anchor_pairset = build_normal_anchor_pairset(
            real_pairset,
            normal_anchors,
            pi_current,
            args,
            cycle,
        )

        prop_pairset = propagate_pairs(real_pairset, z, args)

        # Persist the exact supervision graph for post-hoc appendix analyses.
        # Labels are intentionally absent: directional accuracy is computed
        # later by a separate evaluator and never feeds back into training.
        supervision_path = (
            Path(args.output_dir) / f"cycle_{cycle:02d}"
            / f"{args.dataset}_supervision_relations.npz"
        )
        supervision_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            supervision_path,
            direct_pairs=real_pairset.pairs.astype(np.int64),
            direct_weights=real_pairset.weights.astype(np.float32),
            propagated_pairs=prop_pairset.pairs.astype(np.int64),
            propagated_weights=prop_pairset.weights.astype(np.float32),
            anchor_pairs=anchor_pairset.pairs.astype(np.int64),
            anchor_weights=anchor_pairset.weights.astype(np.float32),
        )

        print(
            f"[cycle {cycle}] "
            f"used_llm_pairs={full_llm_pair_count} "
            f"propagated_pairs={prop_pairset.pairs.shape[0]} "
            f"anchor_pairs={anchor_pairset.pairs.shape[0]} "
            f"normal_anchors={len(normal_anchors)}"
        )

        x_pref_np = compute_pref_feature(
            real_pairset,
            prop_pairset,
            anchor_pairset,
            pi_current,
            nb_nodes,
            args=args,
        )
        preference_path = (
            Path(args.output_dir) / "checkpoints"
            / f"{args.dataset}_cycle_{cycle:02d}_preference.npy"
        )
        preference_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(preference_path, x_pref_np.astype(np.float32))
        model.set_pref(torch.from_numpy(x_pref_np).to(device))
        train_result = short_train_keep_best(
            args,
            model,
            features,
            edge_index,
            data_helper,
            real_pairset,
            prop_pairset,
            anchor_pairset,
            device,
            nb_nodes,
            cycle,
            reference_state=reference_state,
            reference_score=reference_score,
        )

        cycle_records.append(
            {
                "cycle": cycle,
                "requests_file": str(req_path),
                "responses_file": str(resp_path),
                "used_pairs_file": str(used_path),
                "supervision_relations_file": str(supervision_path),
                "llm_diagnostics": llm_diag,
                "llm_pairs": full_llm_pair_count,
                "propagated_pairs": int(prop_pairset.pairs.shape[0]),
                "prop_weight_mean": float(prop_pairset.weights.mean()) if prop_pairset.weights.size else 0.0,
                "prop_weight_min": float(prop_pairset.weights.min()) if prop_pairset.weights.size else 0.0,
                "prop_weight_max": float(prop_pairset.weights.max()) if prop_pairset.weights.size else 0.0,
                "anchor_pairs": int(anchor_pairset.pairs.shape[0]),
                "normal_anchors": int(len(normal_anchors)),
                "anchor_weight_mean": float(anchor_pairset.weights.mean()) if anchor_pairset.weights.size else 0.0,
                "anchor_weight_min": float(anchor_pairset.weights.min()) if anchor_pairset.weights.size else 0.0,
                "anchor_weight_max": float(anchor_pairset.weights.max()) if anchor_pairset.weights.size else 0.0,
                "train": train_result,
            }
        )
        write_cycle_summary(args, cycle_records)
