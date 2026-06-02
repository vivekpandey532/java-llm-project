"""
Download Stack Overflow Java Q&A from HuggingFace and convert to training format.
Run: python scripts/download_stackoverflow.py
"""
import json
import re
from pathlib import Path
from datasets import load_dataset

BASE_DIR = Path(__file__).parent.parent
OUTPUT_FILE = BASE_DIR / "data" / "java_qa.jsonl"

JAVA_KEYWORDS = ["java", "jvm", "jdk", "jre", "class", "interface", "spring",
                 "hibernate", "maven", "gradle", "servlet", "jdbc", "arraylist",
                 "hashmap", "thread", "exception", "generics", "lambda", "stream"]


def is_java_related(text):
    t = text.lower()
    return any(kw in t for kw in JAVA_KEYWORDS)


def clean_html(text):
    return re.sub(r"<[^>]+>", "", text).strip()


def main():
    print("Downloading Stack Exchange instruction dataset...")
    ds = load_dataset("ArmelR/stack-exchange-instruction", split="test", streaming=True)

    count = 0
    target = 5000

    with open(OUTPUT_FILE, "w") as f:
        for row in ds:
            question = clean_html(row.get("question", ""))
            answer = clean_html(row.get("response", ""))

            if not question or not answer:
                continue
            if not is_java_related(question + answer):
                continue
            if len(answer) < 50 or len(answer) > 2000:
                continue

            entry = {"instruction": question[:500], "output": answer[:2000]}
            f.write(json.dumps(entry) + "\n")
            count += 1

            if count % 500 == 0:
                print(f"  Collected {count} pairs...")
            if count >= target:
                break

    print(f"\nSaved {count} Java Q&A pairs to {OUTPUT_FILE}")
    print(f"\nNext steps:")
    print(f"  1. python scripts/prepare_data.py")
    print(f"  2. python scripts/train.py")


if __name__ == "__main__":
    main()
