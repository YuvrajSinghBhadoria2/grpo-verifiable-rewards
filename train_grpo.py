import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer
from grpo_posttraining.rewards import composite_reward


SYSTEM_PROMPT = (
    "You are a precise reasoning assistant. "
    "Show your reasoning, then give the final answer inside \\boxed{...}."
)


def build_dataset(tokenizer, name: str, split: str = "train"):
    raw = load_dataset(name, split=split)

    def map_fn(ex):
        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ex["question"]},
        ]
        return {
            "prompt": tokenizer.apply_chat_template(prompt, tokenize=False),
            "answer": ex["answer"],
        }

    ds = raw.map(map_fn)
    ds = ds.remove_columns([c for c in ds.column_names if c not in ("prompt", "answer")])
    return ds


def make_reward_fn(tokenizer):
    def reward_fn(prompts, completions, answer, **kwargs):
        texts = [c[0]["content"] for c in completions]
        return [composite_reward(t, a, kind="math") for t, a in zip(texts, answer)]

    return reward_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dataset", default="gsm8k", help="dataset path or hub id")
    ap.add_argument("--output", default="./grpo-output")
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto"
    )

    ds = build_dataset(tokenizer, args.dataset)
    reward_fn = make_reward_fn(tokenizer)

    config = GRPOConfig(
        output_dir=args.output,
        num_generations=args.num_generations,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=2,
        learning_rate=1e-6,
        logging_steps=10,
        bf16=True,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=config,
        train_dataset=ds,
    )
    trainer.train()
    trainer.save_model(args.output)


if __name__ == "__main__":
    main()
