"""
Helper: Generate more training data.
This script provides a template to expand your dataset.
Add more Q&A pairs to data/java_qa.jsonl following this pattern.

You can also use this to scrape/convert Java documentation into Q&A format.
"""
import json
from pathlib import Path

DATA_FILE = Path(__file__).parent.parent / "data" / "java_qa.jsonl"

# Add more Java Q&A pairs here
ADDITIONAL_QA = [
    {
        "instruction": "What is the difference between abstract class and interface in Java?",
        "output": "Abstract classes can have constructors, instance variables, and both abstract and concrete methods. A class can extend only one abstract class. Interfaces (since Java 8) can have default and static methods but no constructors or instance state. A class can implement multiple interfaces. Use abstract class for shared state/behavior, interface for defining contracts."
    },
    {
        "instruction": "What is the Java Memory Model?",
        "output": "The Java Memory Model (JMM) defines how threads interact through memory. It specifies rules for visibility and ordering of reads/writes. Key concepts: happens-before relationship, volatile guarantees, synchronized blocks establishing memory barriers. JMM ensures that properly synchronized programs behave consistently across all platforms."
    },
    {
        "instruction": "Explain the SOLID principles in Java.",
        "output": "SOLID: S - Single Responsibility (one class, one reason to change). O - Open/Closed (open for extension, closed for modification). L - Liskov Substitution (subtypes must be substitutable for base types). I - Interface Segregation (prefer small, specific interfaces). D - Dependency Inversion (depend on abstractions, not concretions)."
    },
]


def append_data():
    with open(DATA_FILE, "a") as f:
        for qa in ADDITIONAL_QA:
            f.write(json.dumps(qa) + "\n")
    print(f"Appended {len(ADDITIONAL_QA)} records to {DATA_FILE}")


if __name__ == "__main__":
    append_data()
