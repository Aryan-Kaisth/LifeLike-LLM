"""Evaluate a base or DPO-tuned model on lm-eval benchmarks and held-out test.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import lm_eval
import pandas as pd
import torch
import yaml
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import handle_non_serializable, make_table

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_lm_eval(lm: HFLM, eval_cfg: dict) -> dict[str, dict]:
    """Run chat and few-shot lm-eval task groups using a single loaded HFLM instance."""
    results: dict[str, dict] = {}
    task_groups = (
        (eval_cfg.get("chat_tasks") or [], True),
        (eval_cfg.get("fewshot_tasks") or [], False),
    )
    for tasks, use_chat in task_groups:
        if not tasks:
            continue
        out = lm_eval.simple_evaluate(
            model=lm,
            tasks=tasks,
            num_fewshot=eval_cfg.get("num_fewshot"),
            limit=eval_cfg.get("limit"),
            batch_size=lm.batch_size,
            apply_chat_template=use_chat,
            log_samples=False,
        )
        print(make_table(out))
        results.update(out["results"])
    return results


def _run_in_domain(lm: HFLM, cfg: dict, base_dir: Path, out_dir: Path) -> dict[str, object]:
    """Generate responses on test.jsonl and save predictions to JSONL."""
    in_cfg = cfg["in_domain"]
    df = pd.read_json(base_dir / in_cfg["test_path"], lines=True)
    if in_cfg.get("max_samples"):
        df = df.head(int(in_cfg["max_samples"])).copy()

    tok = lm.tokenizer
    prev_padding = tok.padding_side
    tok.padding_side = "left"

    prompts = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in df["prompt"]
    ]

    responses: list[str] = []
    batch_size = int(in_cfg["batch_size"])
    max_new_tokens = int(in_cfg["max_new_tokens"])

    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                enc = tok(prompts[start : start + batch_size], padding=True, return_tensors="pt").to(lm.model.device)
                gen = lm.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tok.pad_token_id,
                )
                new_tokens = gen[:, enc["input_ids"].shape[1] :]
                responses.extend(tok.batch_decode(new_tokens, skip_special_tokens=True))
    finally:
        tok.padding_side = prev_padding

    preds_path = out_dir / "in_domain_preds.jsonl"
    df["response"] = [r.strip() for r in responses]
    df[["prompt", "prompt_regime", "response"]].to_json(
        preds_path, orient="records", lines=True, force_ascii=False
    )
    return {"num_samples": int(len(df)), "preds_file": preds_path.name}


def run_eval(
    config_path: Path = PROJECT_ROOT / "configs" / "eval.yaml",
    root_dir: Path | None = None,
) -> dict[str, object]:
    """Load config and evaluate the configured model on lm-eval and test.jsonl."""
    base_dir = root_dir or PROJECT_ROOT
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    model_cfg = dict(cfg["model"])
    peft_path = model_cfg.get("peft")
    if peft_path:
        model_cfg["peft"] = str(base_dir / peft_path)

    run_name = Path(peft_path).name if peft_path else "base"
    out_dir = base_dir / cfg["output_dir"] / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    lm = HFLM(**model_cfg)
    summary = {
        "run_name": run_name,
        "model": model_cfg,
        "lm_eval": _run_lm_eval(lm, cfg["lm_eval"]),
        "in_domain": _run_in_domain(lm, cfg, base_dir, out_dir),
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=handle_non_serializable) + "\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    run_eval()
