"""Model-agnostic single-turn inference helpers for causal language models."""

from __future__ import annotations

from typing import Any
import torch


def format_prompt(tokenizer: Any, prompt: str) -> str:
    """Validate a user prompt and format it using the tokenizer chat template."""
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("Prompt must not be empty.")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": clean_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    temperature: float = 1.0,
    top_p: float = 0.9,
    max_new_tokens: int = 512,
) -> str:
    """Format a user prompt and return a single decoded generation from any causal LM."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1.")
    if temperature < 0:
        raise ValueError("temperature must be non-negative.")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in the interval (0, 1].")

    formatted = format_prompt(tokenizer, prompt)
    encoded = tokenizer(formatted, return_tensors="pt")
    device = getattr(model, "device", None)
    inputs = {
        key: val.to(device) if device is not None and hasattr(val, "to") else val
        for key, val in encoded.items()
    }

    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": pad_token_id,
    }
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    prompt_len = inputs["input_ids"].shape[1]
    new_tokens = output_ids[0, prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
