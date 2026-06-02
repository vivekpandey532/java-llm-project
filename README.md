# Java Q&A LLM - Fine-tuned TinyLlama 1.1B

A small LLM fine-tuned on Java Q&A data using LoRA on Mac (Apple Silicon, 32GB RAM).

## Project Structure

```
java-llm-project/
├── data/
│   └── java_qa.jsonl          # Training data (Java Q&A pairs)
├── scripts/
│   ├── prepare_data.py        # Validates and splits dataset
│   ├── train.py               # Fine-tunes model with LoRA
│   ├── merge_model.py         # Merges LoRA adapter with base model
│   ├── inference.py           # Interactive Q&A testing
│   └── generate_data.py       # Helper to add more training data
├── output/                    # Training output and saved models
├── requirements.txt           # Python dependencies
├── SETUP.md                   # Setup guide
└── USAGE.md                   # Usage guide
```

## Hardware Requirements

- Mac with Apple Silicon (M1/M2/M3) and 32GB RAM
- ~10GB free disk space (model download + training artifacts)
- Python 3.10+

## Execution Steps

### Step 1: Setup environment

```bash
cd /Users/vivekpandey/Documents/Project/twdc/java-llm-project
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Prepare training data

Add Java Q&A pairs to `data/java_qa.jsonl` in this format:

```json
{"instruction": "Your Java question here?", "output": "Detailed answer here."}
```

Optionally run the helper to add more sample data:

```bash
python scripts/generate_data.py
```

Then validate and split:

```bash
python scripts/prepare_data.py
```

### Step 3: Fine-tune the model

```bash
python scripts/train.py
```

- First run downloads TinyLlama (~2.2GB)
- Training uses LoRA (only ~1% of parameters are trained)
- Expected time: 2-6 hours depending on dataset size and chip

### Step 4: Merge model (optional)

```bash
python scripts/merge_model.py
```

Creates a standalone model without needing the base model at inference time.

### Step 5: Test the model

```bash
python scripts/inference.py
```

Or use the merged model:

```bash
python scripts/inference.py --merged
```

## Tips for Better Results

- Use **5,000-10,000+** Q&A pairs for meaningful quality
- Cover diverse Java topics: core language, collections, concurrency, Spring, etc.
- Keep answers concise but accurate
- Include code examples in answers where relevant
