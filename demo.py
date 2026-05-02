"""
demo.py - Command-line demo of the RAG Mini Project
Run: python demo.py
 or: python demo.py --api_key sk-or-YOUR_KEY
 or: python demo.py --interactive
"""

import argparse
import os
import sys
from rag_engine import RAGEngine
from sample_docs import SAMPLE_DOCUMENTS


def load_env():
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

load_env()

SAMPLE_QUESTIONS = [
    "What is RAG and how does it work?",
    "What are the steps in a RAG pipeline?",
    "What is the difference between supervised and unsupervised learning?",
    "What is FAISS and why is it used?",
    "How do I use virtual environments in Python?",
    "What is temperature in the context of LLMs?",
]


def print_result(question, result):
    print(f"\n{'─' * 60}")
    print(f"QUESTION: {question}")
    print(f"{'─' * 60}")
    print(f"ANSWER:\n{result['answer']}")
    print(f"\nSOURCES: {', '.join(result['sources'])}")


def run_demo(api_key, interactive=False):
    print("\n=== RAG Mini Project - Document Q&A System ===\n")
    print("Initialising RAG engine...")
    engine = RAGEngine(api_key)
    print(f"Ingesting {len(SAMPLE_DOCUMENTS)} documents...")
    total = engine.ingest(SAMPLE_DOCUMENTS)
    print(f"Done! {total} chunks stored in FAISS index.\n")

    if interactive:
        print("Type your question (or 'quit' to exit):\n")
        while True:
            try:
                question = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nBye!")
                break
            if not question:
                continue
            if question.lower() in ("quit", "exit", "q"):
                print("Bye!")
                break
            result = engine.generate(question)
            print_result(question, result)
    else:
        print("Running sample questions...\n")
        for q in SAMPLE_QUESTIONS:
            result = engine.generate(q)
            print_result(q, result)
        print(f"\n{'=' * 60}")
        print("Demo complete! Run with --interactive for live Q&A.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Mini Project Demo")
    parser.add_argument("--api_key", default=None, help="Your OpenRouter API key")
    parser.add_argument("--interactive", action="store_true", help="Enable interactive mode")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "")
    api_key = api_key.strip()

    if not api_key or api_key == "sk-or-paste-your-key-here":
        print("No API key found. Either:\n"
              "  1. Edit .env  ->  OPENROUTER_API_KEY=sk-or-YOUR_KEY\n"
              "  2. Pass it    ->  python demo.py --api_key sk-or-YOUR_KEY")
        sys.exit(1)

    run_demo(api_key, args.interactive)
