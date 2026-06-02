"""
Compare benchmark results before and after training.
Run: python scripts/compare_benchmarks.py
"""
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "output"

def main():
    before = json.loads((OUTPUT_DIR / "benchmark_results_before_training.json").read_text())
    after = json.loads((OUTPUT_DIR / "benchmark_results.json").read_text())

    print(f"{'Question':<55} {'Before':>8} {'After':>8} {'Diff':>6}")
    print("─" * 80)

    for b, a in zip(before, after):
        q = b["question"][:52] + "..."
        bs = b["finetuned_score"]
        as_ = a["finetuned_score"]
        diff = as_ - bs
        arrow = "↑" if diff > 0 else "↓" if diff < 0 else "="
        print(f"{q:<55} {bs:>6}/10 {as_:>6}/10 {diff:>+4} {arrow}")

    before_avg = sum(r["finetuned_score"] for r in before) / len(before)
    after_avg = sum(r["finetuned_score"] for r in after) / len(after)

    print(f"\n{'═' * 80}")
    print(f"Average BEFORE (10 samples):        {before_avg:.1f}/10")
    print(f"Average AFTER  (5000 samples):      {after_avg:.1f}/10")
    print(f"Overall Improvement:                 {after_avg - before_avg:+.1f}")


if __name__ == "__main__":
    main()
