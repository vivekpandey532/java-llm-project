"""
Step 2: Prepare and validate training data.
Run: python scripts/prepare_data.py
"""
import json
from pathlib import Path
from datasets import Dataset

DATA_FILE = Path(__file__).parent.parent / "data" / "java_qa.jsonl"
OUTPUT_DIR = Path(__file__).parent.parent / "data"


def load_and_validate():
    records = []
    with open(DATA_FILE, "r") as f:
        for i, line in enumerate(f):
            record = json.loads(line.strip())
            assert "instruction" in record and "output" in record, f"Invalid record at line {i+1}"
            records.append(record)
    print(f"Loaded {len(records)} valid records")
    return records


def format_for_training(records):
    """Format into chat-style prompts for TinyLlama."""
    formatted = []
    for r in records:
        text = (
            f"<|system|>\nYou are a Java programming expert. Answer questions clearly and concisely.</s>\n"
            f"<|user|>\n{r['instruction']}</s>\n"
            f"<|assistant|>\n{r['output']}</s>"
        )
        formatted.append({"text": text})
    return formatted


def main():
    records = load_and_validate()
    formatted = format_for_training(records)

    # Split 90/10 train/eval
    split_idx = int(len(formatted) * 0.9)
    train_data = formatted[:split_idx]
    eval_data = formatted[split_idx:]

    Dataset.from_list(train_data).save_to_disk(str(OUTPUT_DIR / "train"))
    Dataset.from_list(eval_data).save_to_disk(str(OUTPUT_DIR / "eval"))
    print(f"Train: {len(train_data)}, Eval: {len(eval_data)}")
    print("Data saved to data/train and data/eval")


if __name__ == "__main__":
    main()
