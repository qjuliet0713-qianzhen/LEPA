"""Reliable preference construction, propagation, anchors, and aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

from .llm_client import default_cycle_paths, read_jsonl


@dataclass
class PairSet:
    pairs: np.ndarray
    weights: np.ndarray
    source: str
    node_scores: np.ndarray | None = None


def safe_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def confidence_weight(confidence, args):
    """Apply Eq. (8): baseline-corrected power confidence calibration."""
    if args.confidence_mode != "power":
        raise ValueError("The released Full model requires power calibration.")
    denominator = max(1.0 - args.confidence_baseline, 1e-12)
    normalized = np.clip(
        (float(confidence) - args.confidence_baseline) / denominator, 0.0, 1.0
    )
    return float(normalized ** args.confidence_gamma)


def build_real_llm_pairset(args, cycle_index):
    """Parse confident A/B LLM responses into directed ranking constraints."""
    requests_file = Path(args.requests_file) if args.requests_file else default_cycle_paths(args, cycle_index)[0]
    responses_file = Path(args.responses_file) if args.responses_file else default_cycle_paths(args, cycle_index)[1]
    requests = {row["pair_id"]: row for row in read_jsonl(requests_file)}
    response_by_id = {}
    for row in read_jsonl(responses_file):
        if "error" not in row:
            response_by_id[row["pair_id"]] = row

    pairs, weights, used_records = [], [], []
    node_score_sum = {}
    node_score_weight = {}
    diag = {
        "requests": len(requests),
        "successful_responses": len(response_by_id),
        "ab_responses": 0,
        "tie_or_uncertain": 0,
        "low_confidence": 0,
        "used_pairs": 0,
    }
    # Absolute endpoint scores are retained as graded unary evidence. They do
    # not create extra pairs and are never used as anomaly labels.
    for pair_id, response in response_by_id.items():
        request = requests.get(pair_id)
        if request is None:
            continue
        confidence = safe_float(response.get("confidence"))
        aggregation_weight = max(float(confidence or 0.0), 0.05)
        for score_key, node_key in (
            ("node_a_anomaly_score", "node_a"),
            ("node_b_anomaly_score", "node_b"),
        ):
            value = safe_float(response.get(score_key))
            if value is None:
                continue
            node = int(request[node_key])
            node_score_sum[node] = node_score_sum.get(node, 0.0) + (
                aggregation_weight * float(np.clip(value, 0.0, 1.0))
            )
            node_score_weight[node] = (
                node_score_weight.get(node, 0.0) + aggregation_weight
            )

    for pair_id, resp in sorted(response_by_id.items()):
        req = requests.get(pair_id)
        if not req:
            continue
        winner = resp.get("winner")
        score_a = safe_float(resp.get("node_a_anomaly_score"))
        score_b = safe_float(resp.get("node_b_anomaly_score"))
        if score_a is not None:
            score_a = float(np.clip(score_a, 0.0, 1.0))
        if score_b is not None:
            score_b = float(np.clip(score_b, 0.0, 1.0))
        if winner == "tie_or_uncertain":
            diag["tie_or_uncertain"] += 1
            continue
        if winner not in ["A", "B"]:
            continue
        diag["ab_responses"] += 1
        confidence = safe_float(resp.get("confidence"))
        if confidence is None or confidence < args.min_confidence:
            diag["low_confidence"] += 1
            continue
        node_a = int(req["node_a"])
        node_b = int(req["node_b"])
        hi, lo = (node_a, node_b) if winner == "A" else (node_b, node_a)
        weight = confidence_weight(confidence, args)
        if weight <= 0:
            diag["low_confidence"] += 1
            continue
        pairs.append([hi, lo])
        weights.append(weight)
        diag["used_pairs"] += 1
        used_records.append(
            {
                "pair_id": pair_id,
                "pair_type": req.get("pair_type"),
                "winner": winner,
                "confidence": confidence,
                "stretched_weight": weight,
                "node_a_anomaly_score": score_a,
                "node_b_anomaly_score": score_b,
                "node_hi": hi,
                "node_lo": lo,
            }
        )
    if not pairs:
        raise RuntimeError("No usable real LLM pairs.")
    averaged_scores = {
        node: total / node_score_weight[node]
        for node, total in node_score_sum.items()
    }
    node_scores = None
    if averaged_scores:
        node_scores = np.full(max(averaged_scores) + 1, np.nan, dtype=np.float32)
        for node, value in averaged_scores.items():
            node_scores[node] = value
    diag["scored_nodes"] = len(averaged_scores)
    return PairSet(
        np.array(pairs, dtype=np.int64),
        np.array(weights, dtype=np.float32),
        "real_llm",
        node_scores,
    ), diag, used_records


def propagate_pairs(seed_pairset, z, args):
    """Expand sparse LLM preferences to nearby nodes in embedding space."""
    propagated = []
    nb_nodes = z.shape[0]

    propagation_pairs = seed_pairset.pairs
    propagation_weights = seed_pairset.weights
    seed_unordered_keys = set(
        tuple(sorted((int(a), int(b)))) for a, b in propagation_pairs
    )

    for (a, b), base_w in tqdm(
        zip(propagation_pairs, propagation_weights),
        total=len(propagation_pairs),
        desc="Propagate",
        leave=True,
    ):
        sim_a = z @ z[a]
        sim_b = z @ z[b]

        k = min(args.prop_topk, nb_nodes)

        top_a = np.argpartition(-sim_a, k - 1)[:k]
        top_b = np.argpartition(-sim_b, k - 1)[:k]
        top_a = top_a[np.argsort(-sim_a[top_a])]
        top_b = top_b[np.argsort(-sim_b[top_b])]

        for u in top_a:
            if sim_a[u] < args.prop_min_sim:
                continue

            for v in top_b:
                if u == v or sim_b[v] < args.prop_min_sim:
                    continue

                u = int(u)
                v = int(v)

                # 排除 LLM pair 重复进入 propagated pairset
                if tuple(sorted((u, v))) in seed_unordered_keys:
                    continue

                propagated.append((u, v, float(base_w * sim_a[u] * sim_b[v])))

    if not propagated:
        return PairSet(
            np.empty((0, 2), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
            "real_llm_propagated_empty",
        )

    merged = {}
    for u, v, w in propagated:
        key = (u, v)
        if key not in merged or merged[key] < w:
            merged[key] = w

    items = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[: args.max_prop_pairs]

    return PairSet(
        np.array([[u, v] for (u, v), _ in items], dtype=np.int64),
        np.array([w for _, w in items], dtype=np.float32),
        "real_llm_propagated",
    )


def build_normal_anchor_pool(pi, adj, args):
    """Choose likely-normal reference nodes without using labels."""
    if not sp.issparse(adj):
        adj = sp.csr_matrix(adj)
    adj = adj.tocsr()

    degree = np.asarray(adj.sum(axis=1)).reshape(-1)

    ratio_k = max(1, int(len(pi) * args.normal_anchor_ratio))
    bottom_nodes = np.argsort(pi)[:ratio_k]

    bottom_nodes = np.array(
        [int(v) for v in bottom_nodes if degree[int(v)] >= args.min_anchor_degree],
        dtype=np.int64,
    )

    if len(bottom_nodes) == 0:
        bottom_nodes = np.argsort(pi)[:ratio_k].astype(np.int64)

    bottom_nodes = bottom_nodes[np.argsort(pi[bottom_nodes])]
    k = min(args.normal_anchor_size, len(bottom_nodes))

    return bottom_nodes[:k].astype(np.int64)


def build_normal_anchor_pairset(real_pairset, normal_anchors, pi, args, cycle_index):
    """Pair each LLM-preferred suspicious node with likely-normal anchors."""
    rng = np.random.default_rng(args.seed + cycle_index * 9173)

    high_nodes = np.unique(real_pairset.pairs[:, 0]).astype(np.int64)

    # Keep anchors independent from direct LLM comparisons.
    llm_touched_nodes = set(real_pairset.pairs.reshape(-1).astype(np.int64).tolist())
    normal_anchors = np.array(
        [int(v) for v in normal_anchors if int(v) not in llm_touched_nodes],
        dtype=np.int64,
    )

    pairs = []
    weights = []
    seen = set()

    for h in high_nodes:
        if len(normal_anchors) == 0:
            break

        m = min(args.normal_anchors_per_positive, len(normal_anchors))
        sampled = rng.choice(normal_anchors, size=m, replace=False)

        for n in sampled:
            h = int(h)
            n = int(n)

            if h == n:
                continue

            key = (h, n)
            if key in seen:
                continue
            seen.add(key)

            normal_conf = float(1.0 - pi[n])
            w = max(normal_conf, 1e-6)

            pairs.append([h, n])
            weights.append(w)

    return PairSet(
        np.array(pairs, dtype=np.int64) if pairs else np.empty((0, 2), dtype=np.int64),
        np.array(weights, dtype=np.float32) if weights else np.empty((0,), dtype=np.float32),
        "normal_anchor",
    )


def compute_pref_feature(
    real_pairset, prop_pairset, anchor_pairset, pi, nb_nodes, args
):
    """Per-node anomaly prior x_pref = [preference-propagated score, pi_v].

    Preference score aggregates confidence-weighted pairwise preferences
    (real LLM + propagated + anchor) per node: +w where the node is the more
    anomalous endpoint, -w where less. Standardized; pi is the contrastive prior.
    """
    s = np.zeros(nb_nodes, dtype=np.float64)
    aggregation_blocks = (
        (real_pairset, args.llm_rank_lambda),
        (prop_pairset, args.prop_rank_lambda),
        (anchor_pairset, args.anchor_rank_lambda),
    )
    for pairset, source_weight in aggregation_blocks:
        if pairset is None or pairset.pairs.shape[0] == 0:
            continue
        preferred = pairset.pairs[:, 0]
        non_preferred = pairset.pairs[:, 1]
        weights = pairset.weights.astype(np.float64) * float(source_weight)
        np.add.at(s, preferred, weights)
        np.add.at(s, non_preferred, -weights)
    if args.retain_absolute_scores and real_pairset.node_scores is not None:
        count = min(nb_nodes, real_pairset.node_scores.shape[0])
        observed = np.flatnonzero(np.isfinite(real_pairset.node_scores[:count]))
        if observed.size:
            values = real_pairset.node_scores[observed].astype(np.float64)
            scale = (
                np.quantile(values, 0.75)
                - np.quantile(values, 0.25)
                + 1e-6
            )
            standardized = (values - np.median(values)) / scale
            s[observed] += np.clip(
                standardized, -args.unary_score_clip, args.unary_score_clip
            )
    s = (s - s.mean()) / (s.std() + 1e-6)
    pi = np.asarray(pi).reshape(-1).astype(np.float32)
    return np.stack([s.astype(np.float32), pi], axis=1)
