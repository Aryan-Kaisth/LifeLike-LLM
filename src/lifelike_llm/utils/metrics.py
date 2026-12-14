"""Load and aggregate evaluation benchmarks, behavioral metrics, and DPO training logs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import statistics
from typing import Any

import emoji

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Matches explicit assistant/identity refusal disclaimers, avoiding topic false positives
# when prompts themselves discuss AI or technology.
_AI_DISCLAIMER_RE = re.compile(
    r"(as an ai|as a language model|ai assistant|ai language model|large language model|"
    r"developed by alibaba|alibaba cloud|"
    r"i don.?t have (?:personal|feelings|emotions|physical|a body|memories|taste|experiences)|"
    r"i do not have (?:personal|feelings|emotions|physical|a body|memories)|"
    r"i don.?t experience|i.?m an ai|i am an ai)",
    re.IGNORECASE,
)
_LIST_LINE_RE = re.compile(r"(^|\n)\s*(?:\d+\.|-|\*)\s+")
_OH_OPENER_RE = re.compile(r"^oh\b", re.IGNORECASE)
_THATS_OPENER_RE = re.compile(r"^that.?s\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class BenchmarkMetric:
    """Paired Base vs. DPO benchmark score (stored as percentages 0-100)."""

    label: str
    samples: int
    base: float
    dpo: float
    base_se: float | None = None
    dpo_se: float | None = None

    @property
    def delta_pts(self) -> float:
        return self.dpo - self.base


@dataclass(frozen=True, slots=True)
class BehavioralSummary:
    """Behavioral evaluation metrics computed over held-out test.jsonl generations."""

    n_samples: int
    disclaimer_rate_pct: float
    followup_question_pct: float
    list_format_pct: float
    mean_words: float
    median_words: float
    short_mean_words: float
    long_mean_words: float
    word_counts: tuple[int, ...]
    starts_oh_pct: float
    starts_thats_pct: float
    has_exclamation_pct: float
    three_plus_exclamations_pct: float
    mean_exclamations: float
    has_question_pct: float
    two_plus_questions_pct: float
    mean_questions: float
    has_emoji_pct: float


@dataclass(frozen=True, slots=True)
class TrainingPoint:
    """Single logged training or validation point from trainer_state.json."""

    step: int
    loss: float | None
    eval_loss: float | None
    reward_accuracy: float | None
    eval_reward_accuracy: float | None
    reward_margin: float | None
    eval_reward_margin: float | None
    eval_logps_chosen: float | None
    eval_logps_rejected: float | None


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Complete evaluation and training summary loaded from repository artifacts."""

    manifest: dict[str, Any]
    overall_benchmarks: tuple[BenchmarkMetric, ...]
    ifeval_metrics: tuple[BenchmarkMetric, ...]
    math_subjects: tuple[BenchmarkMetric, ...]
    bbh_subtasks: tuple[BenchmarkMetric, ...]
    base_behavioral: BehavioralSummary
    dpo_behavioral: BehavioralSummary
    training_points: tuple[TrainingPoint, ...]
    eval_points: tuple[TrainingPoint, ...]
    train_results: dict[str, Any]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _compute_behavioral(rows: list[dict[str, Any]]) -> BehavioralSummary:
    n = len(rows)
    if n == 0:
        raise ValueError("Prediction file contains zero rows.")

    word_counts = tuple(len(str(row["response"]).split()) for row in rows)
    disclaimers = sum(1 for row in rows if _AI_DISCLAIMER_RE.search(str(row["response"])))
    followups = sum(1 for row in rows if str(row["response"]).rstrip().endswith("?"))
    lists = sum(1 for row in rows if _LIST_LINE_RE.search(str(row["response"])))
    short_wc = [len(str(r["response"]).split()) for r in rows if r.get("prompt_regime") == "short"]
    long_wc = [len(str(r["response"]).split()) for r in rows if r.get("prompt_regime") == "long"]
    texts = [str(row["response"]).strip() for row in rows]

    oh_openers = sum(1 for t in texts if _OH_OPENER_RE.match(t))
    thats_openers = sum(1 for t in texts if _THATS_OPENER_RE.match(t))
    excl_counts = [t.count("!") for t in texts]
    q_counts = [t.count("?") for t in texts]
    emoji_hits = sum(1 for t in texts if emoji.emoji_count(t) > 0)

    return BehavioralSummary(
        n_samples=n,
        disclaimer_rate_pct=(disclaimers / n) * 100.0,
        followup_question_pct=(followups / n) * 100.0,
        list_format_pct=(lists / n) * 100.0,
        mean_words=sum(word_counts) / n,
        median_words=float(statistics.median(word_counts)),
        short_mean_words=sum(short_wc) / len(short_wc) if short_wc else 0.0,
        long_mean_words=sum(long_wc) / len(long_wc) if long_wc else 0.0,
        word_counts=word_counts,
        starts_oh_pct=(oh_openers / n) * 100.0,
        starts_thats_pct=(thats_openers / n) * 100.0,
        has_exclamation_pct=(sum(1 for c in excl_counts if c > 0) / n) * 100.0,
        three_plus_exclamations_pct=(sum(1 for c in excl_counts if c >= 3) / n) * 100.0,
        mean_exclamations=sum(excl_counts) / n,
        has_question_pct=(sum(1 for c in q_counts if c > 0) / n) * 100.0,
        two_plus_questions_pct=(sum(1 for c in q_counts if c >= 2) / n) * 100.0,
        mean_questions=sum(q_counts) / n,
        has_emoji_pct=(emoji_hits / n) * 100.0,
    )


def _format_subtask_name(raw_key: str, prefix: str, suffix: str) -> str:
    name = raw_key.removeprefix(prefix).removesuffix(suffix)
    return name.replace("_", " ").title().replace(" And ", " & ").replace("Qa", "QA")


def _extract_ifeval(base_lm: dict[str, Any], dpo_lm: dict[str, Any]) -> tuple[BenchmarkMetric, ...]:
    b_if = base_lm["leaderboard_ifeval"]
    d_if = dpo_lm["leaderboard_ifeval"]
    n = int(b_if["sample_len"])
    specs = (
        ("IFEval Prompt Strict", "prompt_level_strict_acc,none", "prompt_level_strict_acc_stderr,none"),
        ("IFEval Prompt Loose", "prompt_level_loose_acc,none", "prompt_level_loose_acc_stderr,none"),
        ("IFEval Inst Strict", "inst_level_strict_acc,none", "inst_level_strict_acc_stderr,none"),
        ("IFEval Inst Loose", "inst_level_loose_acc,none", "inst_level_loose_acc_stderr,none"),
    )
    metrics: list[BenchmarkMetric] = []
    for label, key, se_key in specs:
        b_se = b_if.get(se_key)
        d_se = d_if.get(se_key)
        metrics.append(
            BenchmarkMetric(
                label=label,
                samples=n,
                base=float(b_if[key]) * 100.0,
                dpo=float(d_if[key]) * 100.0,
                base_se=float(b_se) * 100.0 if isinstance(b_se, (int, float)) else None,
                dpo_se=float(d_se) * 100.0 if isinstance(d_se, (int, float)) else None,
            )
        )
    return tuple(metrics)


def _extract_subtasks(
    base_group: dict[str, Any],
    dpo_group: dict[str, Any],
    *,
    metric_key: str,
    se_key: str,
    prefix: str,
    suffix: str,
) -> tuple[BenchmarkMetric, ...]:
    b_subs = base_group["subtasks"]
    d_subs = dpo_group["subtasks"]
    items = [
        BenchmarkMetric(
            label=_format_subtask_name(key, prefix, suffix),
            samples=int(b_subs[key]["sample_len"]),
            base=float(b_subs[key][metric_key]) * 100.0,
            dpo=float(d_subs[key][metric_key]) * 100.0,
            base_se=float(b_subs[key][se_key]) * 100.0,
            dpo_se=float(d_subs[key][se_key]) * 100.0,
        )
        for key in b_subs
    ]
    return tuple(sorted(items, key=lambda item: item.delta_pts, reverse=True))


def _extract_training(trainer_state: dict[str, Any]) -> tuple[tuple[TrainingPoint, ...], tuple[TrainingPoint, ...]]:
    train_pts: list[TrainingPoint] = []
    eval_pts: list[TrainingPoint] = []
    for entry in trainer_state.get("log_history", []):
        if "loss" in entry:
            train_pts.append(
                TrainingPoint(
                    step=int(entry["step"]),
                    loss=float(entry["loss"]),
                    eval_loss=None,
                    reward_accuracy=float(entry["rewards/accuracies"]) * 100.0,
                    eval_reward_accuracy=None,
                    reward_margin=float(entry["rewards/margins"]),
                    eval_reward_margin=None,
                    eval_logps_chosen=None,
                    eval_logps_rejected=None,
                )
            )
        elif "eval_loss" in entry:
            eval_pts.append(
                TrainingPoint(
                    step=int(entry["step"]),
                    loss=None,
                    eval_loss=float(entry["eval_loss"]),
                    reward_accuracy=None,
                    eval_reward_accuracy=float(entry["eval_rewards/accuracies"]) * 100.0,
                    reward_margin=None,
                    eval_reward_margin=float(entry["eval_rewards/margins"]),
                    eval_logps_chosen=float(entry["eval_logps/chosen"]),
                    eval_logps_rejected=float(entry["eval_logps/rejected"]),
                )
            )
    return tuple(train_pts), tuple(eval_pts)


def load_eval_report(root_dir: Path | None = None) -> EvalReport:
    """Load all benchmark summaries, held-out predictions, and training logs."""
    root = root_dir or PROJECT_ROOT
    manifest = _read_json(root / "data" / "processed" / "manifest.json")
    base_sum = _read_json(root / "outputs" / "evals" / "base" / "summary.json")
    dpo_sum = _read_json(root / "outputs" / "evals" / "dpo_tuned" / "summary.json")
    base_preds = _read_jsonl(root / "outputs" / "evals" / "base" / "in_domain_preds.jsonl")
    dpo_preds = _read_jsonl(root / "outputs" / "evals" / "dpo_tuned" / "in_domain_preds.jsonl")
    trainer_state = _read_json(root / "checkpoint" / "trainer_state.json")
    train_results = _read_json(root / "checkpoint" / "train_results.json")

    base_lm = base_sum["lm_eval"]
    dpo_lm = dpo_sum["lm_eval"]
    ifeval_metrics = _extract_ifeval(base_lm, dpo_lm)
    ifeval_avg = BenchmarkMetric(
        label="IFEval 4-Metric Avg",
        samples=ifeval_metrics[0].samples,
        base=sum(m.base for m in ifeval_metrics) / len(ifeval_metrics),
        dpo=sum(m.dpo for m in ifeval_metrics) / len(ifeval_metrics),
    )

    bbh_over_b = base_lm["leaderboard_bbh"]["overall"]
    bbh_over_d = dpo_lm["leaderboard_bbh"]["overall"]
    bbh_overall = BenchmarkMetric(
        label="BBH (24 Subtasks)",
        samples=int(bbh_over_b["sample_len"]),
        base=float(bbh_over_b["acc_norm,none"]) * 100.0,
        dpo=float(bbh_over_d["acc_norm,none"]) * 100.0,
        base_se=float(bbh_over_b["acc_norm_stderr,none"]) * 100.0,
        dpo_se=float(bbh_over_d["acc_norm_stderr,none"]) * 100.0,
    )

    math_over_b = base_lm["leaderboard_math_hard"]["overall"]
    math_over_d = dpo_lm["leaderboard_math_hard"]["overall"]
    math_overall = BenchmarkMetric(
        label="MATH Hard (7 Subjects)",
        samples=int(math_over_b["sample_len"]),
        base=float(math_over_b["exact_match,none"]) * 100.0,
        dpo=float(math_over_d["exact_match,none"]) * 100.0,
        base_se=float(math_over_b["exact_match_stderr,none"]) * 100.0,
        dpo_se=float(math_over_d["exact_match_stderr,none"]) * 100.0,
    )

    overall_benchmarks = (
        ifeval_metrics[0],
        ifeval_metrics[1],
        ifeval_avg,
        bbh_overall,
        math_overall,
    )
    math_subjects = _extract_subtasks(
        base_lm["leaderboard_math_hard"],
        dpo_lm["leaderboard_math_hard"],
        metric_key="exact_match,none",
        se_key="exact_match_stderr,none",
        prefix="leaderboard_math_",
        suffix="_hard",
    )
    bbh_subtasks = _extract_subtasks(
        base_lm["leaderboard_bbh"],
        dpo_lm["leaderboard_bbh"],
        metric_key="acc_norm,none",
        se_key="acc_norm_stderr,none",
        prefix="leaderboard_bbh_",
        suffix="",
    )
    train_pts, eval_pts = _extract_training(trainer_state)

    return EvalReport(
        manifest=manifest,
        overall_benchmarks=overall_benchmarks,
        ifeval_metrics=ifeval_metrics,
        math_subjects=math_subjects,
        bbh_subtasks=bbh_subtasks,
        base_behavioral=_compute_behavioral(base_preds),
        dpo_behavioral=_compute_behavioral(dpo_preds),
        training_points=train_pts,
        eval_points=eval_pts,
        train_results=train_results,
    )
