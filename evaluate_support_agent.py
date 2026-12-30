import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from grpo_posttraining.support_data import make_eval_examples
from grpo_posttraining.support_eval import summarize_completions


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a base model or LoRA adapter on held-out support tasks."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter")
    parser.add_argument("--eval-size", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=1043)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", default="results/support-evaluation.json")
    args = parser.parse_args()
    if args.eval_size <= 0 or args.max_new_tokens <= 0:
        parser.error("--eval-size and --max-new-tokens must be positive")

    import torch
    from transformers import AutoModelForCausalLM
    from grpo_posttraining.training_utils import (
        choose_torch_dtype,
        format_chat_prompt,
        load_tokenizer,
    )

    tokenizer = load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=choose_torch_dtype()
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    examples = make_eval_examples(args.eval_size, args.eval_seed)
    completions = []
    for example in examples:
        prompt = format_chat_prompt(tokenizer, example["prompt"])
        encoded = tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(device)
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        prompt_length = encoded["input_ids"].shape[1]
        completion = tokenizer.decode(
            output[0, prompt_length:], skip_special_tokens=True
        )
        completions.append(completion)

    metrics, details = summarize_completions(examples, completions)
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "eval_seed": args.eval_seed,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "packages": {
            name: version(name)
            for name in ("transformers", "trl", "datasets", "accelerate", "peft")
        },
        "decoding": {
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
        },
        "metrics": metrics,
        "details": details,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
