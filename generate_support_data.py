import argparse
import json
from pathlib import Path

from grpo_posttraining.support_data import make_eval_examples, make_sft_examples


def write_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/generated")
    parser.add_argument("--train-size", type=int, default=256)
    parser.add_argument("--eval-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train_size <= 0 or args.eval_size <= 0:
        parser.error("--train-size and --eval-size must be positive")

    output_dir = Path(args.output_dir)
    train_seed = args.seed
    eval_seed = args.seed + 1
    write_jsonl(
        output_dir / "support_train.jsonl",
        make_sft_examples(args.train_size, train_seed),
    )
    write_jsonl(
        output_dir / "support_eval.jsonl",
        make_eval_examples(args.eval_size, eval_seed),
    )
    print(
        f"Wrote {args.train_size} train and {args.eval_size} held-out examples "
        f"to {output_dir}"
    )


if __name__ == "__main__":
    main()
