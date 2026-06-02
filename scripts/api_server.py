"""
REST API server for Java Q&A LLM.
Run: python scripts/api_server.py

Endpoint:
  POST /ask  {"question": "your java question"}
  GET  /health
"""
from flask import Flask, request, jsonify
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
import json
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).parent.parent
CONFIG_PATH = BASE_DIR / "config" / "java_keywords.json"

with open(CONFIG_PATH) as f:
    config = json.load(f)

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, str(BASE_DIR / "output" / "lora-adapter"))


def is_java_related(question):
    q = question.lower()
    return any(kw in q for kw in config["keywords"])


@app.route("/ask", methods=["POST"])
def ask():
    question = request.json.get("question", "")

    if not is_java_related(question):
        return jsonify({"answer": config["refusal_message"]})

    prompt = (
        f"<|system|>\nYou are a Java programming expert. Only answer Java-related questions.</s>\n"
        f"<|user|>\n{question}</s>\n"
        f"<|assistant|>\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7, do_sample=True)
    answer = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return jsonify({"answer": answer})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
