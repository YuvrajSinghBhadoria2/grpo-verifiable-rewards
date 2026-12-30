import argparse


SYSTEM_PROMPT = (
    "You are a precise reasoning assistant. "
    "Show your reasoning, then give the final answer inside \\boxed{...}."
)


def build_dataset(tokenizer, name: str, split: str = "train"):
    from datasets import load_dataset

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


def make_reward_fn():
    from grpo_posttraining.rewards import composite_reward
    from grpo_posttraining.support_rewards import completion_text

    def reward_fn(completions, answer, **kwargs):
        if len(completions) != len(answer):
            raise ValueError("completion and answer counts must match")
        texts = [completion_text(completion) for completion in completions]
        return [composite_reward(t, a, kind="math") for t, a in zip(texts, answer)]

    return reward_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dataset", default="gsm8k", help="dataset path or hub id")
    ap.add_argument("--output", default="./grpo-output")
    ap.add_argument("--num_generations", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    if args.num_generations < 2:
        ap.error("--num_generations must be at least 2")
    if args.epochs <= 0:
        ap.error("--epochs must be positive")
    if args.batch <= 0 or args.batch % args.num_generations != 0:
        ap.error("--batch must be a positive multiple of --num_generations")

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from trl import GRPOConfig, GRPOTrainer
    from grpo_posttraining.training_utils import (
        choose_torch_dtype,
        precision_arguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=choose_torch_dtype()
    )
    model.config.use_cache = False

    ds = build_dataset(tokenizer, args.dataset)
    reward_fn = make_reward_fn()

    config = GRPOConfig(
        output_dir=args.output,
        num_generations=args.num_generations,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=2,
        learning_rate=1e-6,
        logging_steps=10,
        **precision_arguments(),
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
