---
base_model: Qwen/Qwen2.5-7B-Instruct
datasets:
- HumanLLMs/Human-Like-DPO-Dataset
language:
- en
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen2.5-7B-Instruct
- dpo
- lora
- trl
- transformers
- conversational
---

# Qwen2.5-7B-Instruct-LifeLike-DPO

LoRA adapter fine-tuned on [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) with Direct Preference Optimization (DPO) to produce warmer, more natural conversational responses while preserving core instruction-following capability.

Trained on a cleaned and deduplicated split of [`HumanLLMs/Human-Like-DPO-Dataset`](https://huggingface.co/datasets/HumanLLMs/Human-Like-DPO-Dataset) (`7,589` train / `892` val / `447` held-out test pairs after normalized prompt deduplication and two-pass emoji/ZWJ removal), following the recipe from [*Enhancing Human-Like Responses in Large Language Models*](https://arxiv.org/abs/2501.05032).

## Quick start

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-7B-Instruct"
adapter_id = "Aryankaisth/Qwen2.5-7B-Instruct-LifeLike-DPO"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id,
    torch_dtype=torch.float16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, adapter_id)

messages = [{"role": "user", "content": "What's your go-to music playlist when you're feeling stressed?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9)

print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Training details

- **Method:** QLoRA (4-bit NF4 base weights, `bfloat16` compute) + DPO (`loss_type: sigmoid`, `beta: 0.1`) on NVIDIA A10G (24 GB)
- **LoRA:** `r=8`, `lora_alpha=4`, `lora_dropout=0.05`, `target_modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Optimization:** `1` epoch (`475` steps), `lr=2e-4`, effective batch size `16` (`2 x 8`), `warmup_steps=10`, `optim=adamw_bnb_8bit`, `max_length=1024`
- **Final validation metrics (step `475`):** `eval_loss=0.0`, `eval_rewards/accuracies=1.0`, `eval_rewards/margins=+30.24`, `eval_logps/chosen=-350.5` vs `eval_logps/rejected=-614.7`

## Evaluation (`float16`, Kaggle `2x T4`)

### Capability retention (`lm-eval`)

| Benchmark | Base | DPO | Delta |
| :--- | :---: | :---: | :---: |
| `leaderboard_ifeval` (`prompt_level_strict_acc`, `541`) | `70.24%` | **`71.53%`** | **`+1.29` pts** |
| `leaderboard_ifeval` (4-metric avg, `541`) | `75.66%` | **`76.72%`** | **`+1.06` pts** |
| `leaderboard_bbh` (24 subtasks, `5,761`) | `55.22%` | **`55.46%`** | **`+0.24` pts** |
| `leaderboard_math_hard` (7 subjects, `1,324`) | `37.61%` | **`38.22%`** | **`+0.60` pts** |

### Held-out conversational test set (`447` prompts)

| Metric | Base | DPO |
| :--- | :---: | :---: |
| AI disclaimers (*"As an AI..."*, *"Alibaba Cloud"*, etc.) | `64.9%` | **`0.7%`** |
| Average response length (words) | `220.3` | **`124.5`** |
| Ends with follow-up question (`?`) | `17.2%` | **`83.2%`** |

> **Note:** DPO-tuned responses strongly adopt a warm, casual tone and can occasionally invent personal anecdotes/preferences on opinion prompts rather than declining as an AI.

## Framework versions

- PEFT `0.22.0`, TRL `1.19.0`, Transformers `5.27.0`, PyTorch `2.15.0`, Datasets `5.2.0`

## Citations

```bibtex
@misc{calik2025enhancinghumanlikeresponseslarge,
  title={Enhancing Human-Like Responses in Large Language Models},
  author={Ethem Ya{\u{g}}{\i}z {\c{C}}al{\i}k and Talha R{\"u}zgar Akku{\c{s}}},
  year={2025},
  eprint={2501.05032},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2501.05032}
}

@inproceedings{rafailov2023direct,
  title={Direct Preference Optimization: Your Language Model is Secretly a Reward Model},
  author={Rafael Rafailov and Archit Sharma and Eric Mitchell and Christopher D. Manning and Stefano Ermon and Chelsea Finn},
  booktitle={NeurIPS},
  year={2023}
}
```
