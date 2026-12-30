import argparse
from pathlib import Path

from grpo_posttraining.support_data import make_grpo_examples
from grpo_posttraining.support_rewards import support_reward


def main():
    parser = argparse.ArgumentParser(
        description="Run GRPO with deterministic support-workflow rewards."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="artifacts/support-sft")
    parser.add_argument("--output", default="artifacts/support-grpo")
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-prompt-length", type=int, default=768)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--focus-hard", action="store_true")
    args = parser.parse_args()
    if args.train_size <= 0 or args.epochs <= 0:
        parser.error("--train-size and --epochs must be positive")
    if args.batch_size <= 0 or args.gradient_accumulation <= 0:
        parser.error("batch size and gradient accumulation must be positive")
    if args.num_generations < 2:
        parser.error("--num-generations must be at least 2")
    if args.batch_size % args.num_generations != 0:
        parser.error(
            "on a single GPU, --batch-size must be divisible by --num-generations"
        )

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from grpo_posttraining.training_utils import (
        choose_torch_dtype,
        format_chat_prompt,
        load_tokenizer,
        precision_arguments,
        write_run_metadata,
    )

    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=choose_torch_dtype()
    )
    adapter_config = Path(args.adapter) / "adapter_config.json"
    if args.adapter and adapter_config.is_file():
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    else:
        parser.error(
            f"SFT adapter not found at {adapter_config}; run train_support_sft.py first"
        )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    examples = make_grpo_examples(args.train_size, args.seed + 10_000, focus_hard=args.focus_hard)
    for example in examples:
        example["prompt"] = format_chat_prompt(tokenizer, example["prompt"])
    dataset = Dataset.from_list(examples)
    precision = precision_arguments()
    training_args = GRPOConfig(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        beta=args.beta,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        **precision,
    )
    run_settings = {
        "adapter": args.adapter,
        "train_size": args.train_size,
        "data_seed": args.seed + 10_000,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "num_generations": args.num_generations,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "focus_hard": args.focus_hard,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_dtype": str(model.dtype),
    }
    write_run_metadata(
        args.output,
        stage="grpo",
        model_name=args.model,
        seed=args.seed,
        training_settings=run_settings,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=support_reward,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
