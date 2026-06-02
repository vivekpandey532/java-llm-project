"""
Split java_qa.jsonl into chunks.
Run: python scripts/chunk_and_train.py
Options:
  --chunk-size 100  (default: 100)
"""
import sys
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_FILE = BASE_DIR / "data" / "java_qa.jsonl"
CHUNKS_DIR = BASE_DIR / "data" / "chunks"


def main():
    chunk_size = 100
    for i, arg in enumerate(sys.argv):
        if arg == "--chunk-size" and i + 1 < len(sys.argv):
            chunk_size = int(sys.argv[i + 1])

    records = [json.loads(line) for line in open(DATA_FILE)]
    total_chunks = (len(records) + chunk_size - 1) // chunk_size

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    for chunk_num in range(1, total_chunks + 1):
        start = (chunk_num - 1) * chunk_size
        end = min(chunk_num * chunk_size, len(records))
        chunk_file = CHUNKS_DIR / f"chunk_{chunk_num}.jsonl"

        with open(chunk_file, "w") as f:
            for record in records[start:end]:
                f.write(json.dumps(record) + "\n")

    print(f"Created {total_chunks} chunks of {chunk_size} in {CHUNKS_DIR}")
    print(f"\nTo train on a specific chunk:")
    print(f"  python scripts/train.py --data data/chunks/chunk_1.jsonl")


if __name__ == "__main__":
    main()
