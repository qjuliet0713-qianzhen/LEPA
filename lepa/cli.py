"""Command-line interface for the paper reproduction package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .config import dump_config, load_config, query_budget


NODE_COUNTS = {
    "Cora": 2_708,
    "Pubmed": 19_717,
    "History": 41_551,
    "Arxiv": 169_343,
}


def _dataset_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", choices=NODE_COUNTS, default="Cora")
    parser.add_argument("--config", help="Optional dataset YAML override.")


def _runtime_options(parser: argparse.ArgumentParser) -> None:
    _dataset_options(parser)
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--num-workers", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lepa",
        description="Reproduction code for LLM-Efficient Preference Alignment.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    config_parser = subparsers.add_parser(
        "config", help="Print the resolved paper configuration."
    )
    _dataset_options(config_parser)

    pretrain_parser = subparsers.add_parser(
        "pretrain", help="Train the Stage-I backbone with SWA."
    )
    _runtime_options(pretrain_parser)
    pretrain_parser.add_argument("--checkpoint")

    align_parser = subparsers.add_parser(
        "align", help="Run offline acquisition, alignment, and readout."
    )
    _runtime_options(align_parser)
    align_parser.add_argument(
        "--stage",
        choices=("prepare", "call", "train", "run"),
        default="run",
        help="prepare requests, call the LLM, replay a cache, or run all steps.",
    )
    align_parser.add_argument("--checkpoint", help="Stage-I checkpoint.")
    align_parser.add_argument("--score-cache")
    align_parser.add_argument("--requests-file")
    align_parser.add_argument("--responses-file")
    align_parser.add_argument("--output-dir")
    align_parser.add_argument("--model")
    align_parser.add_argument("--api-base")
    align_parser.add_argument("--api-key-env")
    align_parser.add_argument("--call-workers", type=int)
    align_parser.add_argument("--overwrite", action="store_true")
    align_parser.add_argument(
        "--strict-deterministic",
        action="store_true",
        help="Enable deterministic PyTorch kernels where available.",
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a saved score vector."
    )
    _dataset_options(evaluate_parser)
    evaluate_parser.add_argument("--data-root", default="data/processed")
    evaluate_parser.add_argument("--score-file", required=True)
    evaluate_parser.add_argument("--output")
    return parser


def _alignment_args(cli_args, config) -> SimpleNamespace:
    dataset = config["dataset"]["name"]
    scoring = config["scoring"]
    acquisition = config["acquisition"]
    prompt = config["prompt"]
    llm = config["llm"]
    reliability = config["reliability"]
    propagation = config["propagation"]
    anchors = config["anchors"]
    stage = config["alignment"]
    readout = config["readout"]
    loss = stage["loss_weights"]
    budget_config = acquisition["budget"]
    budget = query_budget(
        NODE_COUNTS[dataset],
        float(budget_config["scale"]),
        int(budget_config["minimum"]),
        int(budget_config["maximum"]),
    )
    checkpoint = cli_args.checkpoint or f"checkpoints/{dataset}_seed{cli_args.seed}.pt"
    output_dir = cli_args.output_dir or f"outputs/{dataset}/seed_{cli_args.seed}"
    return SimpleNamespace(
        mode=cli_args.stage,
        dataset=dataset,
        data_root=cli_args.data_root,
        seed=cli_args.seed,
        device=cli_args.device,
        num_workers=cli_args.num_workers,
        strict_deterministic=cli_args.strict_deterministic,
        checkpoint=checkpoint,
        score_cache=cli_args.score_cache or "",
        requests_file=cli_args.requests_file or "",
        responses_file=cli_args.responses_file or "",
        output_dir=output_dir,
        # Fixed full-method architecture and one-round protocol.
        embedding_dim=int(config["pretrain"]["embedding_dim"]),
        fusion_mode="m2",
        pref_dim=2,
        outer_cycles=int(stage["rounds"]),
        cycle_start=1,
        inner_epochs=int(stage["epochs"]),
        batch_size=int(stage["batch_size"]),
        lr=float(stage["learning_rate"]),
        weight_decay=float(stage["weight_decay"]),
        margin=float(stage["margin"]),
        rank_batch_size=int(stage["rank_batch_size"]),
        rank_steps_per_epoch=int(stage["rank_steps_per_epoch"]),
        contrast_guard_tolerance=float(stage["contrast_guard_tolerance"]),
        contrast_lambda=float(loss["contrast"]),
        llm_rank_lambda=float(loss["direct"]),
        prop_rank_lambda=float(loss["propagated"]),
        anchor_rank_lambda=float(loss["anchor"]),
        walk_length=int(scoring["walk_length"]),
        negsamp_ratio=int(scoring["negative_samples"]),
        score_rounds=int(scoring["rounds"]),
        score_batch_multiplier=int(scoring["batch_multiplier"]),
        query_budget=budget,
        seed_budget=budget,
        seed_lambda_struct=float(acquisition["prior_weight"]),
        seed_lambda_div=float(acquisition["diversity_weight"]),
        seed_strata=tuple(float(value) for value in acquisition["rank_strata"]),
        seed_fractions=tuple(
            float(value) for value in acquisition["seed_fractions"]
        ),
        global_pair_fraction=float(acquisition["pair_fractions"]["global"]),
        boundary_pair_fraction=float(acquisition["pair_fractions"]["boundary"]),
        neighbor_count=int(prompt["neighbor_count"]),
        max_node_chars=int(prompt["node_max_chars"]),
        max_neighbor_chars=int(prompt["neighbor_max_chars"]),
        prior_percentiles=tuple(
            float(value) for value in prompt["prior_percentiles"]
        ),
        min_confidence=float(reliability["confidence_threshold"]),
        confidence_mode=str(reliability["confidence_mode"]),
        confidence_baseline=float(reliability["confidence_baseline"]),
        confidence_gamma=float(reliability["confidence_exponent"]),
        retain_absolute_scores=bool(reliability["retain_absolute_scores"]),
        unary_score_clip=float(reliability["unary_score_clip"]),
        prop_topk=int(propagation["top_k"]),
        prop_min_sim=float(propagation["minimum_similarity"]),
        max_prop_pairs=int(propagation["maximum_relations"]),
        normal_anchor_ratio=float(anchors["bottom_ratio"]),
        normal_anchor_size=int(anchors["candidate_limit"]),
        min_anchor_degree=int(anchors["minimum_degree"]),
        normal_anchors_per_positive=int(anchors["per_preferred_node"]),
        rank_agreement_threshold=float(readout["agreement_threshold"]),
        adaptive_aligned_weight_cap=float(readout["maximum_aligned_weight"]),
        model=cli_args.model or llm["model"],
        api_base=cli_args.api_base or llm["api_base"],
        api_key_env=cli_args.api_key_env or llm["api_key_env"],
        temperature=float(llm["temperature"]),
        max_tokens=int(llm["max_output_tokens"]),
        call_workers=(
            cli_args.call_workers
            if cli_args.call_workers is not None
            else int(llm["workers"])
        ),
        overwrite=cli_args.overwrite,
        resume_existing_requests=True,
        require_complete_responses=True,
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.dataset, args.config)
    if args.command == "config":
        print(dump_config(config), end="")
        return 0
    if args.command == "pretrain":
        from . import pretrain

        args.checkpoint = args.checkpoint or (
            f"checkpoints/{config['dataset']['name']}_seed{args.seed}.pt"
        )
        pretrain.run(args, config)
        return 0
    if args.command == "align":
        from . import alignment

        resolved = _alignment_args(args, config)
        Path(resolved.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(resolved.output_dir) / "resolved_config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        alignment.run(resolved)
        return 0
    if args.command == "evaluate":
        from . import evaluate

        evaluate.run(args, config)
        return 0
    raise AssertionError(args.command)
