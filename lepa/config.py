"""Configuration loading and validation for the released LEPA pipeline."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml


CONFIG_ROOT = Path(__file__).resolve().parent / "configs"
SUPPORTED_DATASETS = ("Cora", "Pubmed", "History", "Arxiv")


def _merge(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge a mapping without mutating either input."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _merge(dict(result[key]), value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def query_budget(num_nodes: int, scale: float = 2.5, lower: int = 240,
                 upper: int = 1000) -> int:
    """Return the paper's sublinear LLM comparison budget B(N)."""
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive")
    return int(min(max(round(scale * math.sqrt(num_nodes)), lower), upper))


def default_config_path(dataset: str) -> Path:
    canonical = canonical_dataset_name(dataset)
    return CONFIG_ROOT / f"{canonical.lower()}.yaml"


def canonical_dataset_name(dataset: str) -> str:
    aliases = {
        "cora": "Cora",
        "pubmed": "Pubmed",
        "history": "History",
        "arxiv": "Arxiv",
        "ogbn-arxiv": "Arxiv",
        "ogbn_arxiv": "Arxiv",
    }
    key = str(dataset).strip().lower()
    if key not in aliases:
        raise ValueError(
            f"Unsupported dataset {dataset!r}; choose from {SUPPORTED_DATASETS}."
        )
    return aliases[key]


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Top-level YAML value must be a mapping: {path}")
    return payload


def load_config(dataset: str, config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load the shared paper configuration and one dataset override."""
    canonical = canonical_dataset_name(dataset)
    shared = _read_yaml(CONFIG_ROOT / "default.yaml")
    selected_path = Path(config_path) if config_path else default_config_path(canonical)
    if not selected_path.is_absolute():
        selected_path = (Path.cwd() / selected_path).resolve()
    config = _merge(shared, _read_yaml(selected_path))
    config.setdefault("dataset", {})["name"] = canonical
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    """Fail early when a release configuration diverges from the method contract."""
    required_sections = (
        "dataset", "pretrain", "scoring", "acquisition", "prompt", "llm",
        "reliability", "propagation", "anchors", "alignment", "readout",
    )
    missing = [name for name in required_sections if name not in config]
    if missing:
        raise ValueError(f"Missing configuration sections: {missing}")

    dataset = canonical_dataset_name(config["dataset"]["name"])
    if config["alignment"]["fusion"] != "context_deviation":
        raise ValueError("The released full model requires context_deviation fusion.")
    if not config["alignment"]["freeze_backbone"]:
        raise ValueError("The released full model freezes the Stage-I backbone.")
    if int(config["alignment"]["rounds"]) != 1:
        raise ValueError("Main-paper reproduction uses exactly one alignment round.")
    if config["reliability"]["confidence_mode"] != "power":
        raise ValueError("The released full model uses power confidence calibration.")
    if not config["reliability"]["retain_absolute_scores"]:
        raise ValueError("The released full model retains graded endpoint scores.")
    if config["readout"]["mode"] != "rank_agreement":
        raise ValueError("The released full model uses rank-agreement readout.")

    fractions = config["acquisition"]["pair_fractions"]
    fraction_sum = sum(float(fractions[k]) for k in ("global", "boundary", "audit"))
    if abs(fraction_sum - 1.0) > 1e-9:
        raise ValueError("Acquisition pair fractions must sum to one.")

    expected_nodes = {
        "Cora": 2708,
        "Pubmed": 19717,
        "History": 41551,
        "Arxiv": 169343,
    }
    expected_budget = {"Cora": 240, "Pubmed": 351, "History": 510, "Arxiv": 1000}
    budget_cfg = config["acquisition"]["budget"]
    actual = query_budget(
        expected_nodes[dataset],
        float(budget_cfg["scale"]),
        int(budget_cfg["minimum"]),
        int(budget_cfg["maximum"]),
    )
    if actual != expected_budget[dataset]:
        raise ValueError(
            f"Budget rule gives {actual} queries for {dataset}, expected "
            f"{expected_budget[dataset]} from the paper."
        )


def dump_config(config: Mapping[str, Any]) -> str:
    """Serialize a resolved configuration for manifests and CLI inspection."""
    return yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True)
