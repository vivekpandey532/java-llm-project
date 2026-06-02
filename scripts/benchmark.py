"""
Benchmark: Compare model responses before and after fine-tuning.
Run:
  python scripts/benchmark.py           # automated scoring
  python scripts/benchmark.py --manual  # manual rating mode
"""
import sys
import json
import re
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "output"
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
RESULTS_FILE = OUTPUT_DIR / "benchmark_results.json"
MANUAL_MODE = "--manual" in sys.argv

TEST_QUESTIONS = [
    "What is the difference between ArrayList and LinkedList in Java?",
    "Explain the concept of polymorphism in Java.",
    "What is a HashMap and how does it work internally?",
    "What are the differences between abstract class and interface?",
    "How does garbage collection work in Java?",
    "What is the volatile keyword in Java?",
    "Explain Java Stream API with an example.",
    "What is the difference between checked and unchecked exceptions?",
    "How does the synchronized keyword work?",
    "What are lambda expressions in Java 8?",
]


def score_response(question, answer):
    """Score a response 0-10 based on heuristics."""
    score = 0

    if len(answer) > 50:
        score += 2
    if len(answer) > 150:
        score += 1

    if "```" in answer or "    " in answer or ";" in answer:
        score += 2

    java_terms = ["class", "method", "object", "interface", "public", "private",
                  "static", "void", "return", "new", "import", "extends", "implements"]
    matches = sum(1 for t in java_terms if t in answer.lower())
    score += min(matches, 3)

    sentences = answer.split(".")
    unique_ratio = len(set(sentences)) / max(len(sentences), 1)
    if unique_ratio > 0.7:
        score += 2

    return min(score, 10)


def generate_response(model, tokenizer, question):
    prompt = (
        f"<|system|>\nYou are a Java programming expert. Answer questions clearly and concisely.</s>\n"
        f"<|user|>\n{question}</s>\n"
        f"<|assistant|>\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7, do_sample=True)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    print("=" * 60)
    print("BENCHMARK: Base Model vs Fine-tuned Model")
    print(f"Mode: {'MANUAL RATING' if MANUAL_MODE else 'AUTO SCORING'}")
    print("=" * 60)

    print("\nLoading base model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")

    print("Loading fine-tuned model...")
    ft_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
    ft_model = PeftModel.from_pretrained(ft_model, str(OUTPUT_DIR / "lora-adapter"))

    results = []

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n{'─' * 60}")
        print(f"Q{i}: {question}")
        print(f"{'─' * 60}")

        base_answer = generate_response(base_model, tokenizer, question)
        ft_answer = generate_response(ft_model, tokenizer, question)

        print(f"\n[BASE MODEL]:\n{base_answer[:300]}")
        print(f"\n[FINE-TUNED]:\n{ft_answer[:300]}")

        if MANUAL_MODE:
            print("\nRate the answers (1-5):")
            base_score = int(input("  Base model score (1-5): ") or "3")
            ft_score = int(input("  Fine-tuned score (1-5): ") or "3")
        else:
            base_score = score_response(question, base_answer)
            ft_score = score_response(question, ft_answer)
            print(f"\n[BASE SCORE]: {base_score}/10")
            print(f"[FINE-TUNED SCORE]: {ft_score}/10")

        results.append({
            "question": question,
            "base_model_answer": base_answer,
            "finetuned_answer": ft_answer,
            "base_score": base_score,
            "finetuned_score": ft_score,
        })

    # Summary
    max_score = 5 if MANUAL_MODE else 10
    base_avg = sum(r["base_score"] for r in results) / len(results)
    ft_avg = sum(r["finetuned_score"] for r in results) / len(results)

    print(f"\n{'=' * 60}")
    print(f"RESULTS SUMMARY")
    print(f"{'=' * 60}")
    print(f"Average Base Model Score:   {base_avg:.1f}/{max_score}")
    print(f"Average Fine-tuned Score:   {ft_avg:.1f}/{max_score}")
    print(f"Improvement:                {ft_avg - base_avg:+.1f}")
    print(f"{'=' * 60}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Full results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
