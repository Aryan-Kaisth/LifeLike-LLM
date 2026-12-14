"""Clean, deduplicate, split, and save DPO preference data."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Sequence

import emoji
import pandas as pd
import yaml
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIN_RESPONSE_CHARS = 10
SHORT_PROMPT_CHARS = 95
ZWJ_VS_PATTERN = re.compile(r"[\u200d\ufe0e\ufe0f]")
_EMOJI_MARK = "\ue000"
_SPACE_BEFORE_PUNCT = re.compile(rf"(?:[ \t]*{_EMOJI_MARK})+[ \t]*([.,!?;:\)\]]|\n|$)")


def normalize_prompt_key(text: str) -> str:
    """Return a normalized key for prompt deduplication."""
    return " ".join(text.strip().lower().split())


def strip_emojis_and_normalize(text: str) -> str:
    """Strip emojis (including broken ZWJ sequences) and normalize whitespace."""
    # Mark emojis with a sentinel so spaces before punctuation are cleaned surgically.
    s = emoji.replace_emoji(text, replace=_EMOJI_MARK)
    s = ZWJ_VS_PATTERN.sub("", s)
    s = emoji.replace_emoji(s, replace=_EMOJI_MARK)
    s = _SPACE_BEFORE_PUNCT.sub(r"\1", s).replace(_EMOJI_MARK, "")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" ?\n ?", "\n", s)
    return s.strip()


def clean_and_deduplicate(frame: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop nulls/duplicates/invalid pairs, strip emojis, and tag prompt length regime."""
    raw_rows = len(frame)
    df = frame[["prompt", "chosen", "rejected"]].dropna().astype(str).copy()
    non_null_rows = len(df)

    df["prompt"] = df["prompt"].str.strip()
    df["prompt_key"] = df["prompt"].map(normalize_prompt_key)
    df = df.sample(frac=1.0, random_state=seed).drop_duplicates("prompt_key").reset_index(drop=True)
    dedup_rows = len(df)

    df["chosen"] = df["chosen"].map(strip_emojis_and_normalize)
    df["rejected"] = df["rejected"].map(strip_emojis_and_normalize)

    valid = (
        df["prompt"].str.len().gt(0)
        & df["chosen"].str.len().ge(MIN_RESPONSE_CHARS)
        & df["rejected"].str.len().ge(MIN_RESPONSE_CHARS)
        & df["chosen"].ne(df["rejected"])
    )
    df = df.loc[valid].reset_index(drop=True)
    df["prompt_regime"] = df["prompt"].str.len().lt(SHORT_PROMPT_CHARS).map({True: "short", False: "long"})

    stats = {
        "raw_rows": raw_rows,
        "dropped_null_rows": raw_rows - non_null_rows,
        "dropped_duplicate_prompt_rows": non_null_rows - dedup_rows,
        "dropped_invalid_or_degenerate_rows": dedup_rows - len(df),
        "final_clean_rows": len(df),
    }
    return df[["prompt", "chosen", "rejected", "prompt_regime"]], stats


def stratified_split(df: pd.DataFrame, split_cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split df into train/val/test while preserving prompt_regime proportions."""
    seed = split_cfg["seed"]
    train_ratio = split_cfg["train_ratio"]
    val_ratio = split_cfg["val_ratio"]
    stratify_by = split_cfg["stratify_by"]

    parts: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": []}
    for _, group in df.groupby(stratify_by, sort=True):
        shuffled = group.sample(frac=1.0, random_state=seed)
        n = len(shuffled)
        n_train = round(n * train_ratio)
        n_val = round(n * val_ratio)
        parts["train"].append(shuffled.iloc[:n_train])
        parts["val"].append(shuffled.iloc[n_train : n_train + n_val])
        parts["test"].append(shuffled.iloc[n_train + n_val :])

    return tuple(
        pd.concat(parts[name]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        for name in ("train", "val", "test")
    )


def run_prepare(config_path: Path, root_dir: Path | None = None) -> dict[str, object]:
    """Load raw data, clean, split, and save train/val/test files + manifest."""
    base_dir = root_dir or PROJECT_ROOT
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ds_cfg, split_cfg = cfg["dataset"], cfg["split"]

    raw_path = Path(ds_cfg["raw_path"])
    if not raw_path.is_absolute():
        raw_path = base_dir / raw_path
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        load_dataset(ds_cfg["hf_id"], split=ds_cfg["hf_split"]).to_csv(raw_path, index=False)

    clean_df, clean_stats = clean_and_deduplicate(pd.read_csv(raw_path), seed=split_cfg["seed"])
    train_df, val_df, test_df = stratified_split(clean_df, split_cfg)

    out_dir = Path(ds_cfg["processed_dir"])
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = ds_cfg["output_format"]
    splits_summary = {}
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        out_path = out_dir / f"{name}.{ext}"
        if ext == "jsonl":
            df.to_json(out_path, orient="records", lines=True, force_ascii=False)
        else:
            df.to_parquet(out_path, index=False)
        splits_summary[name] = {
            "rows": len(df),
            "prompt_regime_counts": df["prompt_regime"].value_counts().to_dict(),
        }

    manifest = {"cleaning_stats": clean_stats, "splits": splits_summary}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for dataset preparation."""
    parser = argparse.ArgumentParser(description="Clean, split, and save DPO data.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "data.yaml")
    args = parser.parse_args(argv)
    manifest = run_prepare(args.config)
    print(json.dumps(manifest["splits"], indent=2))


if __name__ == "__main__":
    main()
