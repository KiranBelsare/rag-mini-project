# RAG Mini Project - Document Q&A System

**Week 3 Assignment | Retrieval-Augmented Generation**

---

## Problem Statement

Build a Document Q&A System where a user can ask questions and get accurate, grounded answers from a custom knowledge base — without relying on the LLM's general training knowledge.

**Use case:** A student has notes/documents on AI topics and wants to query them conversationally. The system retrieves the most relevant passage and generates a precise, source-cited answer.

<img width="1440" height="900" alt="Screenshot 2026-05-02 at 3 32 32 PM" src="https://github.com/user-attachments/assets/3c4dab36-fde5-409c-9349-3f4ea708fbb2" />

---

## Tools and Technologies

| Component | Technology Used |
|---|---|
| Language | Python 3.10+ |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Database | FAISS (Facebook AI Similarity Search) |
| LLM API | OpenRouter API (openrouter/free — auto-selects best free model) |
| Web UI | Streamlit |
| HTTP Client | requests |

---

## How the RAG System Works

**Ingestion Phase:**
Documents → Split into Chunks → Embed with MiniLM → Store in FAISS Index

**Query Phase:**
User Question → Embed → FAISS Search → Top-K Chunks → Build Prompt → OpenRouter LLM → Final Answer

**Step-by-Step Explanation:**

1. **Chunking** — Each document is split into overlapping 300-word chunks with 50-word overlap to preserve context
2. **Embedding** — all-MiniLM-L6-v2 converts each chunk to a 384-dimensional float vector
3. **Indexing** — FAISS stores all vectors in an IndexFlatL2 index for fast similarity search
4. **Retrieval** — The user question is embedded and FAISS returns the 3 nearest chunks
5. **Augmented Prompt** — Retrieved chunks are injected into the LLM prompt as context
6. **Generation** — OpenRouter (openrouter/free router) auto-selects the best available free model and generates an answer grounded only in the retrieved context

---

## Project Structure

```
rag_project/
├── rag_engine.py      - Core RAG logic (chunking, embedding, retrieval, generation)
├── sample_docs.py     - Knowledge base with 4 documents on AI/ML topics
├── demo.py            - CLI runner with batch and interactive modes
├── app.py             - Streamlit web UI
├── requirements.txt   - All dependencies
├── .env               - API key config (never pushed to GitHub)
├── .gitignore         - Excludes .env and pycache
└── README.md          - This file
```

---

## Setup and Run

### Step 1 - Install dependencies

```
pip install -r requirements.txt
```

### Step 2 - Add your API key

Open the .env file and replace the placeholder:

```
OPENROUTER_API_KEY=sk-or-YOUR_KEY_HERE
```

Get your free key at https://openrouter.ai/keys

### Step 3 - Run the Streamlit Web UI

```
streamlit run app.py
```

### Step 4 - Or run the CLI demo

```
python demo.py
```

### Step 5 - Or run interactive CLI

```
python demo.py --interactive
```

---

## Sample Inputs and Outputs

**Q: What is RAG and how does it work?**

Answer: RAG (Retrieval-Augmented Generation) is an AI framework that combines information retrieval with text generation. Instead of relying solely on a model's training data, it first retrieves relevant documents from a knowledge base and then uses them as context for generating answers.

Source: RAG_Explained.txt

---

**Q: What are the steps in a RAG pipeline?**

Answer: The steps are: (1) Document Ingestion, (2) Embedding, (3) Vector Storage, (4) Query Processing, (5) Retrieval, (6) Generation using retrieved context.

Source: RAG_Explained.txt

---

**Q: What is the difference between supervised and unsupervised learning?**

Answer: Supervised learning uses labeled data to train models, while unsupervised learning works with unlabeled data to discover hidden patterns. Reinforcement learning is reward-based.

Source: AI_Basics.txt

---

**Q: What is the capital of France? (out-of-scope test)**

Answer: I don't have enough information in the provided documents to answer that question.

This proves the system does not hallucinate — it only answers from indexed documents.

---

## Requirements Checklist

| Requirement | Status |
|---|---|
| Uses RAG (retrieve + generate) | Done |
| Uses an LLM API (OpenRouter) | Done |
| Uses a vector database (FAISS) | Done |
| Answers only from provided documents | Done |
| Sample inputs and outputs included | Done |
| Code included | Done |

---

## Key Learning Points

- **Why RAG?** Fine-tuning is expensive and static. RAG lets you update the knowledge base without retraining.
- **Why FAISS?** It performs fast similarity search on millions of vectors with minimal memory overhead.
- **Why chunking?** LLMs have context limits. Chunking ensures relevant focused context rather than entire documents.
- **Why sentence-transformers?** Pre-trained, fast, and accurate for semantic similarity — perfect for retrieval tasks.
