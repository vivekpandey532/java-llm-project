"""
Step 4: Merge LoRA adapter with base model for standalone deployment.
Run: python scripts/merge_model.py
"""
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "output"
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MERGED_DIR = OUTPUT_DIR / "merged-model"


def main():
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, str(OUTPUT_DIR / "lora-adapter"))

    print("Merging weights...")
    merged = model.merge_and_unload()

    merged.save_pretrained(str(MERGED_DIR))
    tokenizer.save_pretrained(str(MERGED_DIR))
    print(f"Merged model saved to {MERGED_DIR}")


if __name__ == "__main__":
    main()
