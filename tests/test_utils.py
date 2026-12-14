"""Tests for evaluation aggregation and README plot generation utilities."""

from __future__ import annotations

from pathlib import Path

from lifelike_llm.utils import generate_all_plots, load_eval_report


def test_load_eval_report_reads_all_artifacts() -> None:
    report = load_eval_report()

    assert report.manifest["cleaning_stats"]["final_clean_rows"] == 8928
    assert len(report.overall_benchmarks) == 5
    assert len(report.ifeval_metrics) == 4
    assert len(report.math_subjects) == 7
    assert len(report.bbh_subtasks) == 24

    assert report.base_behavioral.n_samples == 447
    assert report.dpo_behavioral.n_samples == 447
    assert report.dpo_behavioral.disclaimer_rate_pct == 0.0
    assert report.dpo_behavioral.followup_question_pct > report.base_behavioral.followup_question_pct
    assert report.dpo_behavioral.starts_oh_pct > 50.0
    assert report.dpo_behavioral.mean_exclamations > report.base_behavioral.mean_exclamations
    assert report.dpo_behavioral.mean_questions > report.base_behavioral.mean_questions

    assert len(report.training_points) == 47
    assert len(report.eval_points) == 5
    assert report.eval_points[-1].step == 475


def test_generate_all_plots_writes_png_files(tmp_path: Path) -> None:
    paths = generate_all_plots(output_dir=tmp_path)
    expected = {
        "benchmark_retention.png",
        "bbh_subtask_deltas.png",
        "conversational_shift.png",
        "dpo_quirks_profile.png",
        "dpo_training_dynamics.png",
    }
    assert {p.name for p in paths} == expected
    for path in paths:
        assert path.exists()
        assert path.stat().st_size > 10_000
