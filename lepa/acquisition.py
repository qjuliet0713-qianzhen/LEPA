"""Prior-stratified node selection and complementary pair acquisition."""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .data import load_texts
from .llm_client import default_cycle_paths, read_jsonl, write_jsonl
from .prompts import PROMPT_VERSION, render_system_prompt, render_user_prompt


def truncate(text, max_chars):
    text = re.sub(r"\s+", " ", str(text)).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20].rstrip() + " ... [truncated]"


def get_adj_neighbors(adj):
    if not sp.issparse(adj):
        adj = sp.csr_matrix(adj)
    adj = adj.tocsr()
    return [adj.indices[adj.indptr[i] : adj.indptr[i + 1]].astype(np.int64) for i in range(adj.shape[0])]


def prior_level(pi, node, args):
    lower, upper = args.prior_percentiles
    p40 = np.quantile(pi, lower)
    p80 = np.quantile(pi, upper)
    if pi[node] >= p80:
        return "high"
    if pi[node] >= p40:
        return "medium"
    return "low"


def sample_neighbor_snippets(node, neighbors, texts, pi, args, rng):
    neigh = [int(v) for v in neighbors[node] if int(v) in texts and int(v) != int(node)]
    if not neigh:
        return "- No sampled neighbors available."
    neigh_sorted = sorted(neigh, key=lambda v: float(pi[v]), reverse=True)
    picked = neigh_sorted[: min(2, len(neigh_sorted))]
    rest = [v for v in neigh if v not in set(picked)]
    rng.shuffle(rest)
    picked.extend(rest[: max(args.neighbor_count - len(picked), 0)])
    lines = []
    for idx, nbr in enumerate(picked[: args.neighbor_count], start=1):
        lines.append(
            f"- Neighbor {idx} (node {nbr}, prior={prior_level(pi, nbr, args)}): "
            f"{truncate(texts.get(nbr, ''), args.max_neighbor_chars)}"
        )
    return "\n".join(lines)


def system_prompt(dataset="default"):
    return render_system_prompt(dataset)


def user_prompt(pair, texts, neighbors, pi, args, rng):
    a = int(pair["node_a"])
    b = int(pair["node_b"])
    node_a = {
        "id": a,
        "prior_level": prior_level(pi, a, args),
        "text": truncate(texts.get(a, ""), args.max_node_chars),
        "neighbor_snippets": sample_neighbor_snippets(a, neighbors, texts, pi, args, rng),
    }
    node_b = {
        "id": b,
        "prior_level": prior_level(pi, b, args),
        "text": truncate(texts.get(b, ""), args.max_node_chars),
        "neighbor_snippets": sample_neighbor_snippets(b, neighbors, texts, pi, args, rng),
    }
    return render_user_prompt(args.dataset, node_a, node_b)


def add_pair(pairs, seen, node_a, node_b, pair_type, rng):
    if int(node_a) == int(node_b):
        return False
    a, b = int(node_a), int(node_b)
    if rng.random() < 0.5:
        a, b = b, a
    key = tuple(sorted((a, b)))
    if key in seen:
        return False
    seen.add(key)
    pairs.append({"node_a": a, "node_b": b, "pair_type": pair_type})
    return True


def select_seed_nodes(args, pi, z):
    """Select prior-stratified seeds with the paper's prior/diversity score."""
    if z is None:
        raise ValueError("Graph-aware acquisition requires Stage-I embeddings.")
    order = np.argsort(-np.asarray(pi))
    budget = min(len(order), int(args.seed_budget))
    cuts = args.seed_strata
    fractions = args.seed_fractions
    quotas = [int(round(budget * fraction)) for fraction in fractions]
    quotas[0] += budget - sum(quotas)

    selected = []
    max_similarity = np.full(len(order), -1.0, dtype=np.float64)
    for band_index, quota in enumerate(quotas):
        left = int(round(cuts[band_index] * len(order)))
        right = int(round(cuts[band_index + 1] * len(order)))
        candidates = order[left:right]
        for _ in range(min(quota, candidates.size)):
            diversity = 1.0 - np.maximum(max_similarity[candidates], 0.0)
            utility = (
                args.seed_lambda_struct * pi[candidates]
                + args.seed_lambda_div * diversity
            )
            if selected:
                utility[np.isin(candidates, np.asarray(selected))] = -np.inf
            best = int(candidates[int(np.argmax(utility))])
            selected.append(best)
            np.maximum(max_similarity, z @ z[best], out=max_similarity)
    return np.asarray(selected, dtype=np.int64)


def build_pairs(dataset, seeds, pi, args, cycle_index):
    """Construct global-contrast, boundary, and audit comparisons."""
    rng = random.Random(args.seed + cycle_index * 1009)
    budget = int(args.query_budget)
    global_target = int(round(args.global_pair_fraction * budget))
    boundary_target = int(round(args.boundary_pair_fraction * budget))
    audit_target = budget - global_target - boundary_target

    ranked = [int(node) for node in seeds[np.argsort(-pi[seeds])]]
    top = ranked[: max(2, int(round(0.20 * len(ranked))))]
    bottom = ranked[int(round(0.70 * len(ranked))) :]
    middle = ranked[int(round(0.15 * len(ranked))) : int(round(0.75 * len(ranked)))]
    pairs, seen = [], set()

    def count(pair_type):
        return sum(row["pair_type"] == pair_type for row in pairs)

    attempts = 0
    while count("global_contrast") < global_target and attempts < budget * 100:
        attempts += 1
        add_pair(pairs, seen, rng.choice(top), rng.choice(bottom),
                 "global_contrast", rng)

    candidates = []
    for offset in (1, 2, 3, 5):
        candidates.extend(
            (middle[index], middle[index + offset])
            for index in range(max(len(middle) - offset, 0))
        )
    rng.shuffle(candidates)
    for node_a, node_b in candidates:
        if count("boundary") >= boundary_target:
            break
        add_pair(pairs, seen, node_a, node_b, "boundary", rng)
    attempts = 0
    while count("boundary") < boundary_target and attempts < budget * 100:
        attempts += 1
        node_a, node_b = rng.sample(middle, 2)
        add_pair(pairs, seen, node_a, node_b, "boundary", rng)

    attempts = 0
    while count("audit_random") < audit_target and attempts < budget * 100:
        attempts += 1
        node_a, node_b = rng.sample(ranked, 2)
        add_pair(pairs, seen, node_a, node_b, "audit_random", rng)

    expected = {
        "global_contrast": global_target,
        "boundary": boundary_target,
        "audit_random": audit_target,
    }
    actual = {name: count(name) for name in expected}
    if actual != expected:
        raise RuntimeError(
            f"Could only construct graph-aware pairs {actual}, expected {expected}"
        )
    for index, pair in enumerate(pairs):
        pair["pair_id"] = f"{dataset}-cycle{cycle_index:02d}-{index:04d}"
    return pairs


def prepare_requests(args, cycle_index, seeds, pi, adj):
    """Create LLM comparison requests. Labels are intentionally not stored."""
    requests_file = Path(args.requests_file) if args.requests_file else default_cycle_paths(args, cycle_index)[0]
    if (
        args.resume_existing_requests
        and not args.overwrite
        and requests_file.is_file()
    ):
        existing = read_jsonl(requests_file)
        if not existing:
            raise RuntimeError(f"Existing request cache is empty: {requests_file}")
        print(
            f"[prepare] preserving existing cycle cache "
            f"requests={len(existing)} -> {requests_file}"
        )
        return requests_file
    texts = load_texts(args.dataset, args.data_root)
    neighbors = get_adj_neighbors(adj)
    rng = random.Random(args.seed + cycle_index * 1009)
    rows = []
    pairs = build_pairs(
        args.dataset,
        seeds,
        pi,
        args,
        cycle_index,
    )
    for pair in pairs:
        a = int(pair["node_a"])
        b = int(pair["node_b"])
        rows.append(
            {
                **pair,
                "dataset": args.dataset,
                "prompt_version": PROMPT_VERSION,
                "model": args.model,
                "node_a_prior_level": prior_level(pi, a, args),
                "node_b_prior_level": prior_level(pi, b, args),
                "node_a_pi": float(pi[a]),
                "node_b_pi": float(pi[b]),
                "system_prompt": system_prompt(args.dataset),
                "user_prompt": user_prompt(pair, texts, neighbors, pi, args, rng),
            }
        )
    write_jsonl(requests_file, rows)
    print(f"[prepare] saved {len(rows)} requests -> {requests_file}")
    return requests_file
