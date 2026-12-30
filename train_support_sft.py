import argparse

from grpo_posttraining.support_data import make_sft_examples


def main():
    parser = argparse.ArgumentParser(
        description="SFT a compact model on synthetic support-tool trajectories."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", default="artifacts/support-sft")
    parser.add_argument("--train-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=16)
    args = parser.parse_args()
    if args.train_size <= 0 or args.epochs <= 0:
        parser.error("--train-size and --epochs must be positive")
    if args.batch_size <= 0 or args.gradient_accumulation <= 0:
        parser.error("batch size and gradient accumulation must be positive")

    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from grpo_posttraining.training_utils import (
        CausalSFTDataset,
        load_lora_model,
        load_tokenizer,
        make_sft_collator,
        precision_arguments,
        write_run_metadata,
    )

    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model)
    model = load_lora_model(args.model, args.lora_rank)
    examples = make_sft_examples(args.train_size, args.seed)
    dataset = CausalSFTDataset(examples, tokenizer, args.max_length)
    precision = precision_arguments()
    training_args = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=args.seed,
        **precision,
    )
    run_settings = {
        "train_size": args.train_size,
        "data_seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "lora_rank": args.lora_rank,
        "torch_dtype": str(model.dtype) if hasattr(model, "dtype") else None,
        "cuda_available": torch.cuda.is_available(),
    }
    write_run_metadata(
        args.output,
        stage="sft",
        model_name=args.model,
        seed=args.seed,
        training_settings=run_settings,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=make_sft_collator(tokenizer),
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
