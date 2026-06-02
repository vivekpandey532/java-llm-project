"""
Step 5: Test the fine-tuned model.
Run: python scripts/inference.py

Use --merged flag to use the merged model, otherwise uses LoRA adapter.
"""
import sys
import json
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel
import torch

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "output"
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def load_model(use_merged=False):
    if use_merged:
        model_path = str(OUTPUT_DIR / "merged-model")
        print(f"Loading merged model from {model_path}...")
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    else:
        print("Loading base model + LoRA adapter...")
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
        model = PeftModel.from_pretrained(model, str(OUTPUT_DIR / "lora-adapter"))
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return model, tokenizer


CONFIG_PATH = BASE_DIR / "config" / "java_keywords.json"
with open(CONFIG_PATH) as f:
    _config = json.load(f)
JAVA_KEYWORDS = _config["keywords"]
REFUSAL = _config["refusal_message"]


def is_java_related(question):
    q = question.lower()
    return any(kw in q for kw in JAVA_KEYWORDS)


def ask(question, model, tokenizer):
    prompt = (
        f"<|system|>\nYou are a Java programming expert. Only answer Java-related questions. "
        f"If the question is not about Java programming, politely decline and say you can only help with Java topics.</s>\n"
        f"<|user|>\n{question}</s>\n"
        f"<|assistant|>\n"
    )
    if not is_java_related(question):
        return REFUSAL

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7, do_sample=True)
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.strip()


def main():
    use_merged = "--merged" in sys.argv
    model, tokenizer = load_model(use_merged)

    print("\n=== Java Q&A LLM ===")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("Ask a Java question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        answer = ask(question, model, tokenizer)
        print(f"\nAnswer: {answer}\n")


if __name__ == "__main__":
    main()
