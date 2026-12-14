"""Unit tests for model-agnostic single-turn inference helpers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest
import torch

from lifelike_llm.inference import format_prompt, generate_response


class FakeTokenizer:
    """Minimal mock tokenizer supporting chat template, encode, and decode."""

    def __init__(self, *, pad_token_id: int | None = 0, eos_token_id: int = 2) -> None:
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.template_calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        self.template_calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
            }
        )
        return f"<user>{messages[0]['content']}</user><assistant>"

    def __call__(self, text: str, *, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        return {
            "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        }

    def decode(self, token_ids: torch.Tensor, *, skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens is True
        return "  Warm conversational reply!  "


class FakePeftModel:
    """Minimal mock PEFT model capturing generate kwargs and adapter state."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.adapter_enabled = True
        self.generate_calls: list[dict[str, Any]] = []

    @contextmanager
    def disable_adapter(self):
        prev = self.adapter_enabled
        self.adapter_enabled = False
        try:
            yield
        finally:
            self.adapter_enabled = prev

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.generate_calls.append({"adapter_enabled": self.adapter_enabled, **kwargs})
        input_ids = kwargs["input_ids"]
        new_tokens = torch.tensor([[99, 100]], dtype=input_ids.dtype)
        return torch.cat([input_ids, new_tokens], dim=1)


def test_format_prompt_strips_and_validates() -> None:
    tok = FakeTokenizer()
    out = format_prompt(tok, "  Hello there!  ")
    assert out == "<user>Hello there!</user><assistant>"
    assert tok.template_calls == [
        {
            "messages": [{"role": "user", "content": "Hello there!"}],
            "tokenize": False,
            "add_generation_prompt": True,
        }
    ]

    with pytest.raises(ValueError, match="empty"):
        format_prompt(tok, "   \n  ")


def test_generate_response_sampling_and_token_slicing() -> None:
    tok = FakeTokenizer(pad_token_id=7, eos_token_id=2)
    model = FakePeftModel()

    reply = generate_response(
        model,
        tok,
        "How are you?",
        temperature=0.7,
        top_p=0.9,
        max_new_tokens=128,
    )

    assert reply == "Warm conversational reply!"
    assert len(model.generate_calls) == 1
    call = model.generate_calls[0]
    assert call["do_sample"] is True
    assert call["temperature"] == 0.7
    assert call["top_p"] == 0.9
    assert call["max_new_tokens"] == 128
    assert call["pad_token_id"] == 7


def test_generate_response_greedy_and_pad_fallback() -> None:
    tok = FakeTokenizer(pad_token_id=None, eos_token_id=99)
    model = FakePeftModel()

    generate_response(model, tok, "Explain gravity", temperature=0.0, top_p=0.9, max_new_tokens=64)

    call = model.generate_calls[0]
    assert call["do_sample"] is False
    assert "temperature" not in call
    assert "top_p" not in call
    assert call["pad_token_id"] == 99


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"temperature": -0.1}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_p": 1.1}, "top_p"),
    ],
)
def test_generate_response_rejects_invalid_params(kwargs: dict[str, Any], match: str) -> None:
    tok = FakeTokenizer()
    model = FakePeftModel()
    with pytest.raises(ValueError, match=match):
        generate_response(model, tok, "Hi", **kwargs)


def test_disable_adapter_restores_state_on_error() -> None:
    tok = FakeTokenizer()
    model = FakePeftModel()

    with pytest.raises(ValueError, match="empty"):
        with model.disable_adapter():
            assert model.adapter_enabled is False
            generate_response(model, tok, "   ")

    assert model.adapter_enabled is True
