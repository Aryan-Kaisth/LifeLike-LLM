"""Asset loaders and escaped HTML fragment renderers for the Gradio UI."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from string import Template

import gradio as gr

_APP_DIR = Path(__file__).resolve().parent
_STATIC_DIR = _APP_DIR / "static"
_TEMPLATES_DIR = _APP_DIR / "templates"
_BANNER_DATA_URI = (
    "data:image/jpeg;base64,"
    + base64.b64encode((_STATIC_DIR / "masthead_banner.png").read_bytes()).decode("ascii")
)

FONTS_HEAD_HTML = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?'
    "family=JetBrains+Mono:wght@400;500;600&"
    "family=Plus+Jakarta+Sans:wght@400;500;600;700&"
    'family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">'
)


def load_css() -> str:
    """Read the custom dark editorial CSS stylesheet from static/styles.css."""
    return (_STATIC_DIR / "styles.css").read_text(encoding="utf-8")


def build_gradio_theme() -> gr.themes.Base:
    """Create a locked dark-first Gradio theme (consistent in both light & dark OS modes)."""
    base = gr.themes.Base(
        primary_hue="violet",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="md",
        font=(
            gr.themes.GoogleFont("Plus Jakarta Sans"),
            "ui-sans-serif",
            "system-ui",
            "sans-serif",
        ),
        font_mono=(
            gr.themes.GoogleFont("JetBrains Mono"),
            "ui-monospace",
            "monospace",
        ),
    )
    return base.set(
        body_background_fill="#0a0d12",
        body_background_fill_dark="#0a0d12",
        body_text_color="#f1f5f9",
        body_text_color_dark="#f1f5f9",
        body_text_color_subdued="#94a3b8",
        body_text_color_subdued_dark="#94a3b8",
        background_fill_primary="#111620",
        background_fill_primary_dark="#111620",
        background_fill_secondary="#0c1018",
        background_fill_secondary_dark="#0c1018",
        block_background_fill="#111620",
        block_background_fill_dark="#111620",
        block_border_color="#222b3c",
        block_border_color_dark="#222b3c",
        block_label_background_fill="#151c28",
        block_label_background_fill_dark="#151c28",
        block_label_border_color="#222b3c",
        block_label_border_color_dark="#222b3c",
        block_label_text_color="#94a3b8",
        block_label_text_color_dark="#94a3b8",
        block_title_text_color="#cbd5e1",
        block_title_text_color_dark="#cbd5e1",
        block_info_text_color="#94a3b8",
        block_info_text_color_dark="#94a3b8",
        checkbox_background_color="#182132",
        checkbox_background_color_dark="#182132",
        checkbox_border_color="#323f56",
        checkbox_border_color_dark="#323f56",
        error_background_fill="rgba(127, 29, 29, 0.28)",
        error_background_fill_dark="rgba(127, 29, 29, 0.28)",
        error_text_color="#fecaca",
        error_text_color_dark="#fecaca",
        panel_background_fill="#111620",
        panel_background_fill_dark="#111620",
        panel_border_color="#222b3c",
        panel_border_color_dark="#222b3c",
        border_color_primary="#222b3c",
        border_color_primary_dark="#222b3c",
        border_color_accent="#8b5cf6",
        border_color_accent_dark="#8b5cf6",
        border_color_accent_subdued="rgba(167, 139, 250, 0.36)",
        border_color_accent_subdued_dark="rgba(167, 139, 250, 0.36)",
        color_accent="#8b5cf6",
        color_accent_soft="rgba(139, 92, 246, 0.15)",
        color_accent_soft_dark="rgba(139, 92, 246, 0.15)",
        input_background_fill="#0c1018",
        input_background_fill_dark="#0c1018",
        input_background_fill_focus="#0c1018",
        input_background_fill_focus_dark="#0c1018",
        input_background_fill_hover="#101520",
        input_background_fill_hover_dark="#101520",
        input_border_color="#323f56",
        input_border_color_dark="#323f56",
        input_border_color_focus="#8b5cf6",
        input_border_color_focus_dark="#8b5cf6",
        input_placeholder_color="#64748b",
        input_placeholder_color_dark="#64748b",
        code_background_fill="#0c1018",
        code_background_fill_dark="#0c1018",
        slider_color="#8b5cf6",
        slider_color_dark="#8b5cf6",
        button_primary_background_fill="#7c3aed",
        button_primary_background_fill_dark="#7c3aed",
        button_primary_background_fill_hover="#8b5cf6",
        button_primary_background_fill_hover_dark="#8b5cf6",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#182132",
        button_secondary_background_fill_dark="#182132",
        button_secondary_background_fill_hover="#222e44",
        button_secondary_background_fill_hover_dark="#222e44",
        button_secondary_border_color="#323f56",
        button_secondary_border_color_dark="#323f56",
        button_secondary_text_color="#cbd5e1",
        button_secondary_text_color_dark="#cbd5e1",
        link_text_color="#a78bfa",
        link_text_color_dark="#a78bfa",
    )


def _render_template(filename: str, **values: str) -> str:
    template = Template((_TEMPLATES_DIR / filename).read_text(encoding="utf-8"))
    escaped = {key: html.escape(str(val), quote=True) for key, val in values.items()}
    return template.substitute(**escaped)


def render_masthead(alt: str = "LifeLike LLM") -> str:
    """Render the top editorial masthead HTML banner."""
    return _render_template(
        "masthead.html",
        banner_uri=_BANNER_DATA_URI,
        alt=alt,
    )


def render_model_header(title: str, subtitle: str, badge: str, variant: str) -> str:
    """Render a Base or DPO model column header fragment."""
    return _render_template(
        "model_header.html",
        title=title,
        subtitle=subtitle,
        badge=badge,
        variant=variant,
    )


def render_meta_footer(word_count: int | None = None, elapsed_s: float | None = None, note: str = "") -> str:
    """Render a subtle single-line footer below a response card."""
    parts: list[str] = []
    if word_count is not None:
        parts.append(f"{word_count} words")
    if elapsed_s is not None:
        parts.append(f"{elapsed_s:.2f}s")
    if note:
        parts.append(note)
    text = " · ".join(parts) if parts else "Ready"
    return f'<div class="ll-meta-note">{html.escape(text)}</div>'
