"""Utilities for evaluation aggregation and README chart generation."""

from typing import Any

from lifelike_llm.utils.metrics import (
    BehavioralSummary,
    BenchmarkMetric,
    EvalReport,
    TrainingPoint,
    load_eval_report,
)

__all__ = [
    "BehavioralSummary",
    "BenchmarkMetric",
    "EvalReport",
    "TrainingPoint",
    "generate_all_plots",
    "load_eval_report",
]


def __getattr__(name: str) -> Any:
    if name == "generate_all_plots":
        from lifelike_llm.utils.plots import generate_all_plots

        return generate_all_plots
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
