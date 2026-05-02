"""
rag_engine.py - Core RAG logic
Uses: FAISS (vector store) + Sentence Transformers (embeddings) + OpenRouter (LLM)
"""

import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
EMBED_MODEL_NAME   = "all-MiniLM-L6-v2"
LLM_MODEL          = "openrouter/free"
TOP_K              = 3


class RAGEngine:
    def __init__(self, api_key: str):
        self.api_key  = api_key.strip()
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        self.index    = None
        self.chunks   = []
        self.metadata = []

    def _split_into_chunks(self, text: str, chunk_size: int = 300, overlap: int = 50):
        words  = text.split()
        chunks = []
        step   = chunk_size - overlap
        for i in range(0, len(words), step):
            chunk = " ".join(words[i : i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def ingest(self, documents: list):
        self.chunks   = []
        self.metadata = []
        for doc in documents:
            for c in self._split_into_chunks(doc["content"]):
                self.chunks.append(c)
                self.metadata.append({"source": doc["source"]})
        embeddings = self.embedder.encode(self.chunks, convert_to_numpy=True, show_progress_bar=False).astype("float32")
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)
        return len(self.chunks)

    def retrieve(self, question: str, top_k: int = TOP_K):
        if self.index is None or self.index.ntotal == 0:
            return []
        q_vec = self.embedder.encode([question], convert_to_numpy=True).astype("float32")
        distances, indices = self.index.search(q_vec, top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                results.append({
                    "text":     self.chunks[idx],
                    "source":   self.metadata[idx]["source"],
                    "distance": float(dist),
                })
        return results

    def _build_prompt(self, question: str, context_chunks: list) -> str:
        context = "\n\n---\n\n".join(
            f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
        )
        return (
            "You are a helpful assistant. Answer the question using ONLY the provided context.\n"
            "If the answer is not in the context, say: I don't have enough information in the provided documents.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}\n\n"
            "ANSWER:"
        )

    def generate(self, question: str) -> dict:
        context_chunks = self.retrieve(question)
        if not context_chunks:
            return {"answer": "No documents ingested yet.", "sources": [], "chunks": []}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
            "HTTP-Referer":  "https://rag-mini-project.local",
            "X-Title":       "RAG Mini Project",
        }
        body = {
            "model":      LLM_MODEL,
            "messages":   [{"role": "user", "content": self._build_prompt(question, context_chunks)}],
            "max_tokens": 512,
        }

        try:
            resp = requests.post(OPENROUTER_API_URL, headers=headers, json=body, timeout=30)
            resp.raise_for_status()
            answer = resp.json()["choices"][0]["message"]["content"].strip()
        except requests.exceptions.HTTPError:
            err = resp.json().get("error", {}).get("message", resp.text)
            if resp.status_code == 401:
                answer = "Authentication failed (401). Check your API key in the .env file."
            elif resp.status_code == 402:
                answer = "Insufficient credits (402). Add credits at openrouter.ai/credits."
            else:
                answer = f"API Error {resp.status_code}: {err}"
        except Exception as e:
            answer = f"Request failed: {str(e)}"

        return {
            "answer":  answer,
            "sources": list({c["source"] for c in context_chunks}),
            "chunks":  context_chunks,
        }
