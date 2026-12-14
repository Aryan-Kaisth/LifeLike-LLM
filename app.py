"""Hugging Face Spaces entrypoint (ZeroGPU-ready with safe cpu-basic preview)."""

from __future__ import annotations

import spaces  # Must be imported before torch/transformers on ZeroGPU.

import os
from pathlib import Path
import sys
import time

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import gradio as gr
from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lifelike_llm.app.artifacts import load_inference_defaults, load_saved_prompt_lookup
from lifelike_llm.app.theme import render_meta_footer
from lifelike_llm.app.ui import build_demo, get_launch_kwargs
from lifelike_llm.inference import generate_response

_INF_CFG = load_inference_defaults()
BASE_MODEL_ID = os.getenv("HF_BASE_MODEL_ID", str(_INF_CFG["model"]["pretrained"]))
ADAPTER_REPO_ID = os.getenv("HF_ADAPTER_REPO_ID", str(_INF_CFG["model"]["peft"]))
MODEL_DTYPE = getattr(torch, str(_INF_CFG["model"]["dtype"]))

_HAS_ZEROGPU = os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
_HAS_LARGE_GPU = torch.cuda.is_available() and (
    torch.cuda.get_device_properties(0).total_memory >= 14 * 1024**3
)
_USE_GPU = _HAS_ZEROGPU or _HAS_LARGE_GPU

if _USE_GPU:
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_REPO_ID)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    _base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=MODEL_DTYPE,
    )
    model = PeftModel.from_pretrained(_base_model, ADAPTER_REPO_ID, torch_device="cpu").to("cuda")
    model.eval()
    _SAVED_LOOKUP = {}
else:
    tokenizer = None
    model = None
    _SAVED_LOOKUP = load_saved_prompt_lookup()


@spaces.GPU
def _gpu_arena_generate(
    prompt: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> tuple[str, str, str, str]:
    """Run Base and DPO-aligned inference sequentially inside one ZeroGPU lease."""
    t0 = time.perf_counter()
    with model.disable_adapter():
        base_text = generate_response(
            model,
            tokenizer,
            prompt,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=int(max_new_tokens),
        )
    base_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    dpo_text = generate_response(
        model,
        tokenizer,
        prompt,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=int(max_new_tokens),
    )
    dpo_s = time.perf_counter() - t1

    base_footer = render_meta_footer(
        word_count=len(base_text.split()),
        elapsed_s=base_s,
        note="Adapter disabled",
    )
    dpo_footer = render_meta_footer(
        word_count=len(dpo_text.split()),
        elapsed_s=dpo_s,
        note="LoRA active",
    )
    return base_text, base_footer, dpo_text, dpo_footer


def arena_generate(
    prompt: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> tuple[str, str, str, str]:
    """Route to live GPU generation when available, or saved CPU preview otherwise."""
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt before running a comparison.")

    if _USE_GPU:
        return _gpu_arena_generate(prompt, temperature, top_p, max_new_tokens)

    key = " ".join(prompt.strip().lower().split())
    saved = _SAVED_LOOKUP.get(key)
    if saved is not None:
        return (
            saved.base_response,
            render_meta_footer(
                word_count=len(saved.base_response.split()),
                note="CPU preview · Saved test eval (ZeroGPU required for live decode)",
            ),
            saved.dpo_response,
            render_meta_footer(
                word_count=len(saved.dpo_response.split()),
                note="CPU preview · Saved test eval (ZeroGPU required for live decode)",
            ),
        )

    notice = (
        "**CPU-only environment active:** Live `Qwen2.5-7B-Instruct` (`bfloat16`) inference requires "
        "a GPU (`>=14 GB` VRAM or Hugging Face ZeroGPU `zero-a10g`).\n\n"
        "You can still enter prompts from the held-out test set (`outputs/evals/*/in_domain_preds.jsonl`) "
        "to preview saved Base vs. DPO responses locally."
    )
    footer = render_meta_footer(note="CPU-only Space · No GPU attached")
    return notice, footer, notice, footer


demo = build_demo(generate_fn=arena_generate, inference_cfg=_INF_CFG)

if __name__ == "__main__":
    demo.launch(**get_launch_kwargs())
