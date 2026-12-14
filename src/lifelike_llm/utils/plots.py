"""Generate Obsidian-and-Violet evaluation and training plots for README.md."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from lifelike_llm.utils.metrics import PROJECT_ROOT, BenchmarkMetric, EvalReport, load_eval_report

_BG = "#0A0D12"
_SURFACE = "#111620"
_GRID = "#1E293B"
_BORDER = "#2B3648"
_INK = "#F1F5F9"
_INK_MUTED = "#94A3B8"
_BASE = "#64748B"
_BASE_LIGHT = "#94A3B8"
_DPO = "#8B5CF6"
_DPO_LIGHT = "#A78BFA"
_POS = "#34D399"
_NEG = "#F87171"


def _apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": _BG,
            "axes.facecolor": _SURFACE,
            "axes.edgecolor": _BORDER,
            "axes.labelcolor": _INK_MUTED,
            "axes.titlecolor": _INK,
            "xtick.color": _INK_MUTED,
            "ytick.color": _INK_MUTED,
            "text.color": _INK,
            "grid.color": _GRID,
            "grid.linewidth": 0.7,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 10.5,
        }
    )


def _style_axes(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_BORDER)
    ax.spines["bottom"].set_color(_BORDER)
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.55)
    ax.set_axisbelow(True)


def _save_figure(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240, facecolor=_BG, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return path


def _plot_grouped_horizontal(
    ax: plt.Axes,
    metrics: Sequence[BenchmarkMetric],
    *,
    title: str,
    xlabel: str,
    x_max: float,
) -> None:
    ordered = list(reversed(metrics))
    y = np.arange(len(ordered))
    height = 0.34

    base_vals = [m.base for m in ordered]
    dpo_vals = [m.dpo for m in ordered]
    base_err = [m.base_se or 0.0 for m in ordered]
    dpo_err = [m.dpo_se or 0.0 for m in ordered]

    ax.barh(
        y + height / 2,
        base_vals,
        height=height,
        xerr=base_err if any(base_err) else None,
        color=_BASE,
        alpha=0.88,
        error_kw={"ecolor": _BASE_LIGHT, "elinewidth": 1.1, "capsize": 2.5},
        label="Base (Qwen2.5-7B-Instruct)",
    )
    ax.barh(
        y - height / 2,
        dpo_vals,
        height=height,
        xerr=dpo_err if any(dpo_err) else None,
        color=_DPO,
        alpha=0.95,
        error_kw={"ecolor": _DPO_LIGHT, "elinewidth": 1.1, "capsize": 2.5},
        label="DPO-Aligned (LifeLike LoRA)",
    )

    for idx, m in enumerate(ordered):
        right = max(m.base + (m.base_se or 0.0), m.dpo + (m.dpo_se or 0.0))
        sign = "+" if m.delta_pts >= 0 else ""
        color = _POS if m.delta_pts >= 0 else _NEG
        ax.text(
            right + 1.4,
            idx,
            f"{m.dpo:.1f}% ({sign}{m.delta_pts:.2f} pts)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=color,
        )

    ax.set_yticks(y, [m.label for m in ordered], fontsize=10)
    ax.set_xlim(0, x_max)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, loc="left")
    _style_axes(ax, grid_axis="x")


def plot_benchmark_retention(report: EvalReport, output_path: Path) -> Path:
    """Plot overall lm-eval capability retention and MATH Hard 7-subject scores."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"wspace": 0.46})
    fig.subplots_adjust(top=0.79)
    fig.suptitle(
        "Core Capability Retention Across Open LLM Leaderboard v2 Benchmarks (±1 SE)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    _plot_grouped_horizontal(
        ax_left,
        report.overall_benchmarks,
        title="Overall Retention (n = 7,626 evals)",
        xlabel="Score (%)",
        x_max=108,
    )
    math_sorted = sorted(report.math_subjects, key=lambda m: m.dpo, reverse=True)
    _plot_grouped_horizontal(
        ax_right,
        math_sorted,
        title="MATH Hard by Subject (n = 1,324)",
        xlabel="Exact Match (%)",
        x_max=98,
    )

    handles, labels = ax_left.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=2,
        frameon=True,
        facecolor=_SURFACE,
        edgecolor=_BORDER,
    )
    return _save_figure(fig, output_path)


def plot_bbh_subtask_deltas(report: EvalReport, output_path: Path) -> Path:
    """Plot diverging percentage-point deltas across all 24 BBH subtasks."""
    subtasks = list(reversed(report.bbh_subtasks))
    y = np.arange(len(subtasks))
    deltas = [m.delta_pts for m in subtasks]
    colors = [_POS if d >= 0 else _NEG for d in deltas]

    fig, ax = plt.subplots(figsize=(11.5, 7.8))
    ax.axvline(0.0, color=_BASE_LIGHT, linewidth=1.1, linestyle="-")
    ax.hlines(y, 0.0, deltas, color=colors, linewidth=2.4, alpha=0.88)
    ax.scatter(deltas, y, color=colors, s=52, zorder=3)

    for idx, d in enumerate(deltas):
        offset = 0.14 if d >= 0 else -0.14
        ha = "left" if d >= 0 else "right"
        sign = "+" if d >= 0 else ""
        ax.text(d + offset, idx, f"{sign}{d:.1f}", va="center", ha=ha, fontsize=8.8, color=_INK_MUTED)

    overall_delta = next(m.delta_pts for m in report.overall_benchmarks if "BBH" in m.label)
    ax.set_yticks(y, [m.label for m in subtasks], fontsize=9.2)
    ax.set_xlim(-5.2, 4.2)
    ax.set_xlabel("Score Delta: DPO-Aligned − Base (percentage points)", labelpad=8)
    ax.set_title(
        f"BBH 24-Subtask Delta Profile (n = 5,761 · Overall +{overall_delta:.2f} pts)",
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    _style_axes(ax, grid_axis="x")
    return _save_figure(fig, output_path)


def plot_conversational_shift(report: EvalReport, output_path: Path) -> Path:
    """Plot held-out behavioral shift rates and response word-count distributions."""
    b = report.base_behavioral
    d = report.dpo_behavioral

    fig, (ax_rates, ax_len) = plt.subplots(1, 2, figsize=(14.0, 5.3), gridspec_kw={"wspace": 0.25})
    fig.subplots_adjust(top=0.84)
    fig.suptitle(
        f"Held-Out Conversational Alignment Shift (test.jsonl, n = {b.n_samples})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    labels = ["AI Disclaimer\nRate", "Follow-Up\nQuestion (?)", "Rigid Markdown\nLists"]
    base_vals = [b.disclaimer_rate_pct, b.followup_question_pct, b.list_format_pct]
    dpo_vals = [d.disclaimer_rate_pct, d.followup_question_pct, d.list_format_pct]
    x = np.arange(len(labels))
    w = 0.34

    ax_rates.bar(x - w / 2, base_vals, width=w, color=_BASE, alpha=0.88, label="Base Model")
    ax_rates.bar(x + w / 2, dpo_vals, width=w, color=_DPO, alpha=0.95, label="DPO-Aligned")

    for i, (bv, dv) in enumerate(zip(base_vals, dpo_vals)):
        ax_rates.text(i - w / 2, bv + 1.8, f"{bv:.1f}%", ha="center", va="bottom", fontsize=9.5, color=_BASE_LIGHT)
        ax_rates.text(i + w / 2, dv + 1.8, f"{dv:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=_DPO_LIGHT)

    ax_rates.set_xticks(x, labels, fontsize=10)
    ax_rates.set_ylim(0, 98)
    ax_rates.set_ylabel("Share of Responses (%)", labelpad=8)
    ax_rates.set_title("Behavioral & Tone Metrics", fontsize=12, fontweight="bold", loc="left", pad=10)
    _style_axes(ax_rates, grid_axis="y")
    ax_rates.legend(frameon=True, facecolor=_SURFACE, edgecolor=_BORDER, loc="upper right")

    bins = np.linspace(0, 550, 28)
    b_wc = np.clip(b.word_counts, 0, 550)
    d_wc = np.clip(d.word_counts, 0, 550)
    ax_len.hist(b_wc, bins=bins, color=_BASE, alpha=0.48, edgecolor=_BASE_LIGHT, linewidth=0.7, label=f"Base (mean {b.mean_words:.1f}w)")
    ax_len.hist(d_wc, bins=bins, color=_DPO, alpha=0.58, edgecolor=_DPO_LIGHT, linewidth=0.7, label=f"DPO (mean {d.mean_words:.1f}w)")
    ax_len.axvline(b.mean_words, color=_BASE_LIGHT, linestyle="--", linewidth=1.6)
    ax_len.axvline(d.mean_words, color=_DPO_LIGHT, linestyle="--", linewidth=1.8)

    ax_len.set_xlim(0, 560)
    ax_len.set_xlabel("Response Word Count (clipped at 550w)", labelpad=8)
    ax_len.set_ylabel("Test Prompts", labelpad=8)
    ax_len.set_title(
        f"Length Distribution (Median {b.median_words:.0f}w → {d.median_words:.0f}w)",
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    _style_axes(ax_len, grid_axis="y")
    ax_len.legend(frameon=True, facecolor=_SURFACE, edgecolor=_BORDER, loc="upper right")

    return _save_figure(fig, output_path)


def plot_training_dynamics(report: EvalReport, output_path: Path) -> Path:
    """Plot QLoRA DPO loss, preference accuracy, and implicit reward margins."""
    tr_steps = [p.step for p in report.training_points]
    tr_loss = [p.loss for p in report.training_points]
    tr_acc = [p.reward_accuracy for p in report.training_points]
    tr_margin = [p.reward_margin for p in report.training_points]

    ev_steps = [p.step for p in report.eval_points]
    ev_margin = [p.eval_reward_margin for p in report.eval_points]
    ev_acc = [p.eval_reward_accuracy for p in report.eval_points]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.0, 5.0), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(top=0.84)
    fig.suptitle(
        "QLoRA + DPO Training Dynamics (1 Epoch · 475 Steps · β = 0.1)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    ax_left.plot(tr_steps, tr_loss, color=_DPO_LIGHT, linewidth=2.2, label="Train DPO Loss")
    ax_left.set_xlabel("Optimizer Step", labelpad=8)
    ax_left.set_ylabel("DPO Loss", color=_DPO_LIGHT, labelpad=8)
    ax_left.set_ylim(-0.02, 0.56)
    ax_left.set_title("DPO Loss & Preference Accuracy", fontsize=12, fontweight="bold", loc="left", pad=10)
    _style_axes(ax_left, grid_axis="y")

    ax_acc = ax_left.twinx()
    ax_acc.spines["top"].set_visible(False)
    ax_acc.spines["right"].set_color(_BORDER)
    ax_acc.plot(tr_steps, tr_acc, color=_POS, linewidth=1.8, linestyle="--", alpha=0.9, label="Train Reward Acc (%)")
    ax_acc.scatter(ev_steps, ev_acc, color=_POS, s=46, zorder=4, label="Eval Reward Acc (100%)")
    ax_acc.set_ylabel("Preference Accuracy (%)", color=_POS, labelpad=8)
    ax_acc.set_ylim(65, 105)

    lines_l, labels_l = ax_left.get_legend_handles_labels()
    lines_r, labels_r = ax_acc.get_legend_handles_labels()
    ax_left.legend(lines_l + lines_r, labels_l + labels_r, loc="center right", frameon=True, facecolor=_SURFACE, edgecolor=_BORDER)

    ax_right.plot(tr_steps, tr_margin, color=_DPO, linewidth=2.1, alpha=0.9, label="Train Margin (chosen − rejected)")
    ax_right.plot(ev_steps, ev_margin, color=_POS, marker="o", linewidth=2.0, markersize=6, label="Val Margin (step 475: +30.24)")
    ax_right.set_xlabel("Optimizer Step", labelpad=8)
    ax_right.set_ylabel("Implicit Reward Margin", labelpad=8)
    ax_right.set_title("Chosen vs. Rejected Reward Margin", fontsize=12, fontweight="bold", loc="left", pad=10)
    _style_axes(ax_right, grid_axis="y")
    ax_right.legend(loc="lower right", frameon=True, facecolor=_SURFACE, edgecolor=_BORDER)

    return _save_figure(fig, output_path)


def plot_quirks_profile(report: EvalReport, output_path: Path) -> Path:
    """Plot stylistic quirks observed on held-out test.jsonl after DPO alignment."""
    b = report.base_behavioral
    d = report.dpo_behavioral

    quirk_metrics = (
        BenchmarkMetric('Starts with "Oh..."', b.n_samples, b.starts_oh_pct, d.starts_oh_pct),
        BenchmarkMetric('Starts with "That\'s..."', b.n_samples, b.starts_thats_pct, d.starts_thats_pct),
        BenchmarkMetric("Uses Any Exclamation (!)", b.n_samples, b.has_exclamation_pct, d.has_exclamation_pct),
        BenchmarkMetric("Uses >= 3 Exclamations (!)", b.n_samples, b.three_plus_exclamations_pct, d.three_plus_exclamations_pct),
        BenchmarkMetric("Uses >= 2 Questions (?)", b.n_samples, b.two_plus_questions_pct, d.two_plus_questions_pct),
        BenchmarkMetric("Contains Any Emoji", b.n_samples, b.has_emoji_pct, d.has_emoji_pct),
    )

    fig, (ax_pct, ax_avg) = plt.subplots(
        1,
        2,
        figsize=(14.5, 4.9),
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.34},
    )
    fig.subplots_adjust(top=0.80)
    fig.suptitle(
        f"Observed Stylistic Quirks on Held-Out Test Set (test.jsonl, n = {b.n_samples})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    _plot_grouped_horizontal(
        ax_pct,
        quirk_metrics,
        title="Opener & Punctuation Repetition Rates",
        xlabel="Share of Responses (%)",
        x_max=148,
    )
    ax_pct.set_xticks([0, 20, 40, 60, 80, 100])

    labels = ["Avg ! per Reply", "Avg ? per Reply"]
    base_avgs = [b.mean_exclamations, b.mean_questions]
    dpo_avgs = [d.mean_exclamations, d.mean_questions]
    x = np.arange(len(labels))
    w = 0.34

    ax_avg.bar(x - w / 2, base_avgs, width=w, color=_BASE, alpha=0.88, label="Base Model")
    ax_avg.bar(x + w / 2, dpo_avgs, width=w, color=_DPO, alpha=0.95, label="DPO-Aligned")
    for idx, (bv, dv) in enumerate(zip(base_avgs, dpo_avgs)):
        ax_avg.text(idx - w / 2, bv + 0.07, f"{bv:.2f}", ha="center", va="bottom", fontsize=9.8, color=_BASE_LIGHT)
        ax_avg.text(idx + w / 2, dv + 0.07, f"{dv:.2f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=_DPO_LIGHT)

    ax_avg.set_xticks(x, labels, fontsize=10)
    ax_avg.set_ylim(0, 3.05)
    ax_avg.set_ylabel("Mean Marks per Response", labelpad=8)
    ax_avg.set_title("Punctuation Density", fontsize=12, fontweight="bold", loc="left", pad=12)
    _style_axes(ax_avg, grid_axis="y")

    handles, legend_labels = ax_avg.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=2,
        frameon=True,
        facecolor=_SURFACE,
        edgecolor=_BORDER,
    )
    return _save_figure(fig, output_path)


def generate_all_plots(
    root_dir: Path | None = None,
    output_dir: Path | None = None,
) -> list[Path]:
    """Load evaluation/training artifacts and render all README charts."""
    _apply_theme()
    root = root_dir or PROJECT_ROOT
    out = output_dir or (root / "assets" / "plots")
    report = load_eval_report(root)

    return [
        plot_benchmark_retention(report, out / "benchmark_retention.png"),
        plot_bbh_subtask_deltas(report, out / "bbh_subtask_deltas.png"),
        plot_conversational_shift(report, out / "conversational_shift.png"),
        plot_quirks_profile(report, out / "dpo_quirks_profile.png"),
        plot_training_dynamics(report, out / "dpo_training_dynamics.png"),
    ]


if __name__ == "__main__":
    for written in generate_all_plots():
        print(f"Saved plot: {written}")
