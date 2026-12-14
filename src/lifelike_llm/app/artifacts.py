"""Lightweight YAML/JSONL loaders for inference defaults and CPU-preview examples."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class SavedComparison:
    """Paired Base and DPO-aligned test prediction for CPU preview fallback."""

    prompt: str
    base_response: str
    dpo_response: str


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_saved_prompt_lookup(root_dir: Path | None = None) -> dict[str, SavedComparison]:
    """Build a normalized prompt -> saved Base/DPO comparison lookup from test evals."""
    base_dir = root_dir or PROJECT_ROOT
    eval_root = base_dir / "outputs" / "evals"
    base_path = eval_root / "base" / "in_domain_preds.jsonl"
    dpo_path = eval_root / "dpo_tuned" / "in_domain_preds.jsonl"
    if not base_path.exists() or not dpo_path.exists():
        return {}

    base_preds = _read_jsonl(base_path)
    dpo_preds = _read_jsonl(dpo_path)
    lookup: dict[str, SavedComparison] = {}
    for b_row, d_row in zip(base_preds, dpo_preds):
        prompt = str(b_row["prompt"])
        key = " ".join(prompt.strip().lower().split())
        lookup[key] = SavedComparison(
            prompt=prompt,
            base_response=str(b_row["response"]),
            dpo_response=str(d_row["response"]),
        )
    return lookup


def load_inference_defaults(root_dir: Path | None = None) -> dict[str, Any]:
    """Read inference model IDs, dtype, and default generation parameters."""
    base_dir = root_dir or PROJECT_ROOT
    cfg_path = base_dir / "configs" / "inference.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
