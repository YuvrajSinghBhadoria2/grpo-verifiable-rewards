from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def choose_torch_dtype():
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def precision_arguments() -> dict[str, bool]:
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    return {"bf16": use_bf16, "fp16": use_cuda and not use_bf16}


def load_tokenizer(model_name: str, padding_side: str = "right"):
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be 'left' or 'right'")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("the tokenizer must define an EOS or padding token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def format_chat_prompt(tokenizer, prompt: str) -> str:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("the selected model tokenizer must define a chat template")
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise customer-support agent. Follow the policy and "
                "tool schema in the user message, and return only the requested JSON."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def load_lora_model(model_name: str, rank: int):
    if rank <= 0:
        raise ValueError("LoRA rank must be positive")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=choose_torch_dtype()
    )
    model.config.use_cache = False
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES,
    )
    return get_peft_model(model, peft_config)


class CausalSFTDataset(torch.utils.data.Dataset):
    def __init__(self, examples: list[dict[str, str]], tokenizer, max_length: int):
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        if tokenizer.eos_token_id is None:
            raise ValueError("the tokenizer must define an EOS token")
        self.rows = []
        for example in examples:
            prompt_ids = tokenizer(
                format_chat_prompt(tokenizer, example["prompt"]),
                add_special_tokens=False,
            )["input_ids"]
            completion_ids = tokenizer(
                example["completion"], add_special_tokens=False
            )["input_ids"]
            completion_ids = completion_ids + [tokenizer.eos_token_id]
            if len(completion_ids) >= max_length:
                raise ValueError(
                    f"completion for {example['task_id']} exceeds max_length"
                )
            prompt_ids = prompt_ids[-(max_length - len(completion_ids)) :]
            input_ids = prompt_ids + completion_ids
            self.rows.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": [-100] * len(prompt_ids) + completion_ids,
                }
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        return self.rows[index]


def make_sft_collator(tokenizer):
    def collate(features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_length = max(len(row["input_ids"]) for row in features)
        input_ids = torch.full(
            (len(features), max_length),
            tokenizer.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros((len(features), max_length), dtype=torch.long)
        labels = torch.full((len(features), max_length), -100, dtype=torch.long)
        for index, row in enumerate(features):
            length = len(row["input_ids"])
            input_ids[index, :length] = torch.tensor(row["input_ids"])
            attention_mask[index, :length] = 1
            labels[index, :length] = torch.tensor(row["labels"])
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


def write_run_metadata(
    output_dir: str,
    *,
    stage: str,
    model_name: str,
    seed: int,
    training_settings: dict[str, Any],
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "stage": stage,
        "model": model_name,
        "seed": seed,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "packages": {
            name: version(name)
            for name in ("transformers", "trl", "datasets", "accelerate", "peft")
        },
        "training_settings": training_settings,
    }
    (output / "run_config.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
