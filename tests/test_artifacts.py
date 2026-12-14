"""Unit tests for inference defaults and CPU-preview saved prompt lookup."""

from __future__ import annotations

import json
from pathlib import Path

from lifelike_llm.app.artifacts import load_inference_defaults, load_saved_prompt_lookup


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_load_saved_prompt_lookup_normalizes_keys(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "outputs" / "evals" / "base" / "in_domain_preds.jsonl",
        [{"prompt": "  Hello   World?  ", "response": "Base reply"}],
    )
    _write_jsonl(
        tmp_path / "outputs" / "evals" / "dpo_tuned" / "in_domain_preds.jsonl",
        [{"prompt": "  Hello   World?  ", "response": "DPO reply"}],
    )

    lookup = load_saved_prompt_lookup(tmp_path)
    assert "hello world?" in lookup
    assert lookup["hello world?"].base_response == "Base reply"
    assert lookup["hello world?"].dpo_response == "DPO reply"


def test_load_saved_prompt_lookup_missing_files_returns_empty(tmp_path: Path) -> None:
    assert load_saved_prompt_lookup(tmp_path) == {}


def test_load_real_repo_inference_defaults_and_saved_lookup() -> None:
    cfg = load_inference_defaults()
    assert cfg["model"]["pretrained"] == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg["model"]["peft"] == "Aryankaisth/Qwen2.5-7B-Instruct-LifeLike-DPO"
    assert cfg["generation"]["temperature"] == 1.0

    lookup = load_saved_prompt_lookup()
    assert len(lookup) == 447
