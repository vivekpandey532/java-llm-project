# Setup Guide

## Prerequisites

- macOS with Apple Silicon (M1/M2/M3)
- 32GB RAM
- Python 3.10 or higher
- ~10GB free disk space
- Internet connection (for downloading the base model)

## Step 1: Install Python (if not already installed)

```bash
# Using Homebrew
brew install python@3.11
```

Verify:

```bash
python3 --version
```

## Step 2: Clone/Open the project

```bash
cd /Users/vivekpandey/Documents/Project/twdc/java-llm-project
```

## Step 3: Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt.

## Step 4: Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs:
- `transformers` — Hugging Face model library
- `peft` — Parameter-Efficient Fine-Tuning (LoRA)
- `trl` — Transformer Reinforcement Learning (SFTTrainer)
- `datasets` — Dataset loading and processing
- `accelerate` — Distributed/device training support
- `torch` — PyTorch (with MPS backend for Mac)
- `sentencepiece` / `protobuf` — Tokenizer dependencies

## Step 5: Verify installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'MPS available: {torch.backends.mps.is_available()}')"
```

Expected output:

```
PyTorch: 2.x.x
MPS available: True
```

## Step 6: Prepare training data

The project includes 10 sample Q&A pairs in `data/java_qa.jsonl`. For real training, you need more data.

**Option A — Add manually:**

Edit `data/java_qa.jsonl` and add entries:

```json
{"instruction": "What is a Java lambda expression?", "output": "A lambda expression is an anonymous function introduced in Java 8. Syntax: (parameters) -> expression or (parameters) -> { statements }. Used primarily with functional interfaces like Runnable, Comparator, and Stream operations."}
```

**Option B — Run the data generator:**

```bash
python scripts/generate_data.py
```

**Option C — Bulk import:**

If you have Q&A data from another source (CSV, JSON), convert it to JSONL format with `instruction` and `output` fields.

## Step 7: Validate data

```bash
python scripts/prepare_data.py
```

This validates all records and creates train/eval splits in `data/train/` and `data/eval/`.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `MPS available: False` | Update macOS to 12.3+ and reinstall PyTorch |
| Out of memory during training | Reduce `per_device_train_batch_size` to 1 in `train.py` |
| Slow download of model | Use a stable internet connection; model is ~2.2GB |
| `ModuleNotFoundError` | Ensure venv is activated: `source venv/bin/activate` |
| `torch` install fails | Try: `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
