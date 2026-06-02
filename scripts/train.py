"""
Step 3: Fine-tune TinyLlama 1.1B with LoRA.
Run: python scripts/train.py

On Mac 32GB RAM, this runs in float16 without quantization.
Expected time: 2-6 hours depending on dataset size and M-chip generation.
"""
from pathlib import Path
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
import torch

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

# Model
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def main():
    # Detect device
    if torch.backends.mps.is_available():
        device_map = "mps"
        dtype = torch.float16
        print("Using Apple MPS (Metal)")
    else:
        device_map = "cpu"
        dtype = torch.float32
        print("Using CPU")

    # Load tokenizer and model
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        device_map="auto",
    )

    # LoRA config
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load data
    import sys
    data_flag = None
    for i, arg in enumerate(sys.argv):
        if arg == "--data" and i + 1 < len(sys.argv):
            data_flag = sys.argv[i + 1]

    if data_flag:
        # Load from a specific JSONL file (e.g., a chunk)
        import json
        records = [json.loads(line) for line in open(BASE_DIR / data_flag)]
        formatted = []
        for r in records:
            text = (
                f"<|system|>\nYou are a Java programming expert. Answer questions clearly and concisely.</s>\n"
                f"<|user|>\n{r['instruction']}</s>\n"
                f"<|assistant|>\n{r['output']}</s>"
            )
            formatted.append({"text": text})
        from datasets import Dataset
        split_idx = max(int(len(formatted) * 0.9), 1)
        train_dataset = Dataset.from_list(formatted[:split_idx])
        eval_dataset = Dataset.from_list(formatted[split_idx:])
    else:
        # Load from prepared data (default)
        train_dataset = load_from_disk(str(DATA_DIR / "train"))
        eval_dataset = load_from_disk(str(DATA_DIR / "eval"))

    # Training config (optimized for Mac 32GB)
    sft_config = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        fp16=False,
        bf16=False,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch",
        optim="adamw_torch",
        report_to="none",
        dataset_text_field="text",
        max_length=512,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        args=sft_config,
    )

    print("Starting training...")
    trainer.train()

    # Save
    model.save_pretrained(str(OUTPUT_DIR / "lora-adapter"))
    tokenizer.save_pretrained(str(OUTPUT_DIR / "lora-adapter"))
    print(f"Model saved to {OUTPUT_DIR / 'lora-adapter'}")


if __name__ == "__main__":
    main()
