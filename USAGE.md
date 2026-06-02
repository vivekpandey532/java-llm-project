# Usage Guide

## Training the Model

### 1. Prepare data

```bash
source venv/bin/activate
python scripts/prepare_data.py
```

Output:

```
Loaded 13 valid records
Train: 11, Eval: 2
Data saved to data/train and data/eval
```

### 2. Start training

```bash
python scripts/train.py
```

You'll see output like:

```
Loading TinyLlama/TinyLlama-1.1B-Chat-v1.0...
Using Apple MPS (Metal)
trainable params: 4,194,304 || all params: 1,100,048,384 || trainable%: 0.38
Starting training...
```

Training logs will show loss decreasing over time. Lower loss = better learning.

### 3. Merge (optional)

```bash
python scripts/merge_model.py
```

This creates a standalone model at `output/merged-model/` that doesn't need the base model for inference.

## Using the Model

### Interactive mode

```bash
python scripts/inference.py
```

Example session:

```
=== Java Q&A LLM ===
Type 'quit' to exit.

Ask a Java question: What is polymorphism in Java?

Answer: Polymorphism allows objects of different classes to be treated as objects
of a common superclass. In Java, it manifests as method overriding (runtime
polymorphism) and method overloading (compile-time polymorphism)...

Ask a Java question: quit
```

### Using merged model

```bash
python scripts/inference.py --merged
```

### Programmatic usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

# Load
model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0", torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, "./output/lora-adapter")
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Ask
prompt = "<|system|>\nYou are a Java programming expert.</s>\n<|user|>\nWhat is a thread pool?</s>\n<|assistant|>\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7, do_sample=True)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Adding More Training Data

The more quality data you provide, the better the model performs.

### Recommended data sources

- Oracle Java documentation (convert to Q&A)
- Stack Overflow Java tag (top-voted answers)
- Java textbooks (summarize into Q&A)
- Generate synthetic data using a larger model

### Data format

Each line in `data/java_qa.jsonl`:

```json
{"instruction": "Clear, specific Java question", "output": "Accurate, concise answer"}
```

### Best practices for training data

- Keep questions focused on one topic
- Answers should be 2-5 sentences (or include short code snippets)
- Cover breadth: core Java, collections, streams, concurrency, Spring, testing, design patterns
- Avoid overly long answers (model has 512 token context during training)

### After adding data

```bash
python scripts/prepare_data.py   # Re-validate and split
python scripts/train.py          # Re-train
```

## Using with REST API (Any Java Application)

Run the Python API server and call it from any Java app via HTTP.

### Step 1: Start the API server

```bash
source venv/bin/activate
pip install flask
python scripts/api_server.py
```

Server starts at `http://localhost:5000`.

### Step 2: Test with curl

```bash
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a HashMap in Java?"}'
```

### Step 3: Java client (plain Java 11+)

```java
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

public class JavaLLMClient {

    private static final String API_URL = "http://localhost:5000/ask";
    private final HttpClient client = HttpClient.newHttpClient();

    public String askQuestion(String question) throws Exception {
        String json = "{\"question\": \"" + question.replace("\"", "\\\"") + "\"}";

        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(API_URL))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(json))
                .build();

        HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());
        return response.body();
    }

    public static void main(String[] args) throws Exception {
        JavaLLMClient client = new JavaLLMClient();
        String response = client.askQuestion("What is polymorphism in Java?");
        System.out.println(response);
    }
}
```

### Step 4: Spring Boot with RestTemplate

```java
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;
import org.springframework.http.*;
import java.util.Map;

@Service
public class LLMService {

    private static final String API_URL = "http://localhost:5000/ask";
    private final RestTemplate restTemplate = new RestTemplate();

    public String ask(String question) {
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);

        Map<String, String> body = Map.of("question", question);
        HttpEntity<Map<String, String>> request = new HttpEntity<>(body, headers);

        ResponseEntity<Map> response = restTemplate.postForEntity(API_URL, request, Map.class);
        return (String) response.getBody().get("answer");
    }
}
```

### API Endpoints

| Method | Endpoint | Body | Response |
|--------|----------|------|----------|
| POST | `/ask` | `{"question": "..."}` | `{"answer": "..."}` |
| GET | `/health` | — | `{"status": "ok"}` |

### Architecture

```
Java App  →  HTTP POST  →  Python Flask Server (port 5000)  →  Your Model
          ←  JSON       ←
```

---

## Using with Spring AI (Java Application)

Integrate your fine-tuned model directly into a Java/Spring Boot app using Ollama + Spring AI. No custom REST API needed.

### Prerequisites

```bash
brew install ollama
```

### Step 1: Merge the model

```bash
source venv/bin/activate
python scripts/merge_model.py
```

This creates a standalone model at `output/merged-model/`.

### Step 2: Convert to GGUF format

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
python convert_hf_to_gguf.py /Users/vivekpandey/Documents/Project/twdc/java-llm-project/output/merged-model --outfile java-qa-model.gguf
```

### Step 3: Create Ollama model

Create a file called `Modelfile` in the project root:

```
FROM ./java-qa-model.gguf

SYSTEM "You are a Java programming expert. Only answer Java-related questions."

PARAMETER temperature 0.7
```

Register and test:

```bash
ollama serve
ollama create java-qa -f Modelfile
ollama run java-qa "What is polymorphism in Java?"
```

### Step 4: Add Spring AI dependency

`pom.xml`:

```xml
<dependency>
    <groupId>org.springframework.ai</groupId>
    <artifactId>spring-ai-ollama-spring-boot-starter</artifactId>
</dependency>
```

### Step 5: Configure

`application.yml`:

```yaml
spring:
  ai:
    ollama:
      base-url: http://localhost:11434
      chat:
        model: java-qa
```

### Step 6: Use in Java code

```java
import org.springframework.ai.chat.ChatClient;
import org.springframework.stereotype.Service;

@Service
public class JavaQAService {

    private final ChatClient chatClient;

    public JavaQAService(ChatClient chatClient) {
        this.chatClient = chatClient;
    }

    public String ask(String question) {
        return chatClient.prompt()
                .user(question)
                .call()
                .content();
    }
}
```

### Architecture

```
Java/Spring App  →  Spring AI  →  Ollama  →  Your Fine-tuned Model
```

No custom Python server needed. Ollama handles model serving, Spring AI handles the connection.

---

## Model Limitations

- 1.1B parameters is small — complex multi-step reasoning may be weak
- Quality depends entirely on training data quantity and diversity
- May hallucinate on topics not covered in training data
- Not suitable for production use without further evaluation
- 512 token max context during training limits answer length
