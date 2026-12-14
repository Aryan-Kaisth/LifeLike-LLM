"""Pure Gradio Blocks layout and event wiring for the LifeLike LLM Arena."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import gradio as gr

from lifelike_llm.app.artifacts import load_inference_defaults
from lifelike_llm.app.theme import (
    FONTS_HEAD_HTML,
    build_gradio_theme,
    load_css,
    render_masthead,
    render_meta_footer,
    render_model_header,
)

GenerateFn = Callable[[str, float, float, int], tuple[str, str, str, str]]

_DEFAULT_PLACEHOLDER = ""
_BASE_NOTE = "Adapter disabled"
_DPO_NOTE = "LoRA r=8 · DPO β=0.1"
_LOADING_WAVE_HTML = (
    '<div class="ll-wave-loader" role="status" aria-label="Generating response">'
    '<span class="ll-wave-dot"></span>'
    '<span class="ll-wave-dot"></span>'
    '<span class="ll-wave-dot"></span>'
    "</div>"
)


def _loading_arena_state(prompt: str) -> tuple[str, str, str, str]:
    """Validate input and show a synchronized 3-dot wave loader in both response cards."""
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt before running a comparison.")
    return (
        _LOADING_WAVE_HTML,
        render_meta_footer(note=_BASE_NOTE),
        _LOADING_WAVE_HTML,
        render_meta_footer(note=_DPO_NOTE),
    )


def _reset_arena_state() -> tuple[str, str, str, str]:
    """Restore idle response placeholders if generation fails."""
    return (
        _DEFAULT_PLACEHOLDER,
        render_meta_footer(note=_BASE_NOTE),
        _DEFAULT_PLACEHOLDER,
        render_meta_footer(note=_DPO_NOTE),
    )


def _build_settings_sidebar(
    inf_cfg: dict[str, Any],
) -> tuple[gr.Slider, gr.Slider, gr.Slider]:
    """Build the collapsible right-hand parameter drawer."""
    gen_cfg = inf_cfg["generation"]
    default_temp = float(gen_cfg["temperature"])
    default_top_p = float(gen_cfg["top_p"])
    default_max_tokens = int(gen_cfg["max_new_tokens"])

    with gr.Sidebar(
        label="Generation Settings",
        open=False,
        position="right",
        width=310,
        elem_classes=["ll-settings-sidebar"],
    ):
        gr.HTML(
            '<div class="ll-sidebar-head">'
            '<div class="ll-sidebar-title">Generation Settings</div>'
            '<p class="ll-sidebar-sub">Sampling controls for Side-by-Side Arena.</p>'
            "</div>"
        )
        temperature = gr.Slider(
            minimum=0.0,
            maximum=1.5,
            value=default_temp,
            step=0.05,
            label="Temperature",
            info="0 = deterministic greedy decoding",
        )
        top_p = gr.Slider(
            minimum=0.1,
            maximum=1.0,
            value=default_top_p,
            step=0.05,
            label="Top-p (nucleus sampling)",
        )
        max_new_tokens = gr.Slider(
            minimum=64,
            maximum=1024,
            value=default_max_tokens,
            step=32,
            label="Max New Tokens",
        )
        reset_btn = gr.Button(
            "Reset Defaults",
            variant="secondary",
            elem_classes=["ll-secondary-btn"],
        )
        reset_btn.click(
            fn=lambda: (default_temp, default_top_p, default_max_tokens),
            outputs=[temperature, top_p, max_new_tokens],
            show_progress="hidden",
        )

    return temperature, top_p, max_new_tokens


def _build_arena(
    *,
    generate_fn: GenerateFn,
    base_model_id: str,
    adapter_id: str,
    temperature: gr.Slider,
    top_p: gr.Slider,
    max_new_tokens: gr.Slider,
) -> None:
    with gr.Column(elem_classes=["ll-workbench-card"]):
        with gr.Column(elem_classes=["ll-prompt-wrap"]):
            prompt_input = gr.Textbox(
                label="Prompt",
                show_label=False,
                container=False,
                placeholder="Add prompt here...",
                lines=3,
                elem_classes=["ll-prompt-box"],
            )
            run_btn = gr.Button(
                "↑",
                variant="primary",
                elem_classes=["ll-send-circle-btn"],
            )

    with gr.Row(equal_height=True, elem_classes=["ll-arena-row"]):
        with gr.Column(elem_classes=["ll-model-col", "ll-model-col--base"]):
            gr.HTML(
                render_model_header(
                    title="Base Model",
                    subtitle=base_model_id,
                    badge="Baseline",
                    variant="base",
                )
            )
            base_output = gr.Markdown(
                value=_DEFAULT_PLACEHOLDER,
                elem_classes=["ll-response-body"],
                buttons=["copy"],
            )
            base_meta = gr.HTML(render_meta_footer(note=_BASE_NOTE))

        with gr.Column(elem_classes=["ll-model-col", "ll-model-col--dpo"]):
            gr.HTML(
                render_model_header(
                    title="LifeLike-LLM DPO-Aligned",
                    subtitle=adapter_id,
                    badge="DPO-Aligned",
                    variant="dpo",
                )
            )
            dpo_output = gr.Markdown(
                value=_DEFAULT_PLACEHOLDER,
                elem_classes=["ll-response-body"],
                buttons=["copy"],
            )
            dpo_meta = gr.HTML(render_meta_footer(note=_DPO_NOTE))

    outputs = [base_output, base_meta, dpo_output, dpo_meta]
    start_event = gr.on(
        triggers=[run_btn.click, prompt_input.submit],
        fn=_loading_arena_state,
        inputs=[prompt_input],
        outputs=outputs,
        queue=False,
        show_progress="hidden",
    )
    gen_event = start_event.success(
        fn=generate_fn,
        inputs=[prompt_input, temperature, top_p, max_new_tokens],
        outputs=outputs,
        show_progress="hidden",
    )
    gen_event.failure(
        fn=_reset_arena_state,
        outputs=outputs,
        queue=False,
        show_progress="hidden",
    )


def build_demo(
    *,
    generate_fn: GenerateFn,
    root_dir: Path | None = None,
    inference_cfg: dict[str, Any] | None = None,
) -> gr.Blocks:
    """Construct the single-page Gradio Blocks interface."""
    inf_cfg = inference_cfg or load_inference_defaults(root_dir)
    base_model_id = os.getenv("HF_BASE_MODEL_ID", str(inf_cfg["model"]["pretrained"]))
    adapter_id = os.getenv("HF_ADAPTER_REPO_ID", str(inf_cfg["model"]["peft"]))

    with gr.Blocks(title="LifeLike LLM", fill_width=False) as demo:
        temperature, top_p, max_new_tokens = _build_settings_sidebar(inf_cfg)
        gr.HTML(render_masthead(), elem_classes=["ll-masthead-block"])
        _build_arena(
            generate_fn=generate_fn,
            base_model_id=base_model_id,
            adapter_id=adapter_id,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )

    return demo


def get_launch_kwargs() -> dict[str, Any]:
    """Return Gradio 6 launch styling arguments (theme, css, head)."""
    return {
        "theme": build_gradio_theme(),
        "css": load_css(),
        "head": FONTS_HEAD_HTML,
    }
