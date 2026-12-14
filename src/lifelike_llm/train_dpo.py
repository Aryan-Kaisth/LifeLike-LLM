"""Fine-tune Qwen2.5-7B-Instruct with QLoRA + DPO on the cleaned preference pairs."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_dpo_trainer(
    config_path: Path = PROJECT_ROOT / "configs" / "train.yaml",
    root_dir: Path | None = None,
) -> dict[str, float]:
    """Load config/splits, run QLoRA DPO training, and save the LoRA adapter."""
    base_dir = root_dir or PROJECT_ROOT
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    out_dir = base_dir / cfg["output_dir"]

    ds = load_dataset(
        "json",
        data_files={
            "train": str(base_dir / data_cfg["train_path"]),
            "validation": str(base_dir / data_cfg["val_path"]),
        },
    ).map(
        lambda row: {
            "prompt": [{"role": "user", "content": row["prompt"]}],
            "chosen": [{"role": "assistant", "content": row["chosen"]}],
            "rejected": [{"role": "assistant", "content": row["rejected"]}],
        },
        remove_columns=["prompt_regime"],
    )

    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=getattr(torch, model_cfg["dtype"]),
            bnb_4bit_use_double_quant=True,
        )
        if model_cfg.get("load_in_4bit")
        else None
    )

    trainer = DPOTrainer(
        model=model_cfg["pretrained"],
        ref_model=None,
        args=DPOConfig(
            output_dir=str(out_dir),
            model_init_kwargs={"dtype": model_cfg["dtype"]},
            **cfg["dpo"],
        ),
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        quantization_config=bnb_config,
        peft_config=LoraConfig(**cfg["lora"]),
    )
    result = trainer.train()
    trainer.save_model(str(out_dir))
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    return result.metrics


if __name__ == "__main__":
    run_dpo_trainer()