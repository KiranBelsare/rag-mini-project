"""
app.py - Streamlit Web UI for the RAG Mini Project
Run: streamlit run app.py
"""

import os
import streamlit as st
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

st.set_page_config(page_title="RAG Document Q&A", page_icon="📚", layout="wide")

st.title("📚 RAG Mini Project — Document Q&A System")
st.caption("Retrieval-Augmented Generation using FAISS + Sentence Transformers + OpenRouter LLM")

with st.sidebar:
    st.header("⚙️ Configuration")

    # Hide the eye/reveal button so API key stays masked
    st.markdown("""
        <style>
        [data-testid="stTextInputRootElement"] button { display: none !important; }
        </style>
    """, unsafe_allow_html=True)

    api_key = st.text_input(
        "OpenRouter API Key",
        type="password",
        value=os.environ.get("OPENROUTER_API_KEY", ""),
        placeholder="sk-or-...",
    )

    st.markdown("---")
    st.subheader("📄 Knowledge Base")
    for doc in SAMPLE_DOCUMENTS:
        st.markdown(f"- `{doc['source']}`")
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Documents are chunked and embedded")
    st.markdown("2. FAISS index is built")
    st.markdown("3. Question is embedded and searched")
    st.markdown("4. Top chunks are passed to LLM")
    st.markdown("5. Answer is generated")


@st.cache_resource(show_spinner="Loading embedding model and building FAISS index...")
def get_engine(key):
    engine = RAGEngine(key)
    engine.ingest(SAMPLE_DOCUMENTS)
    return engine


if not api_key:
    st.info("Enter your OpenRouter API key in the sidebar to get started.")
    st.stop()

api_key = api_key.strip()

if not api_key.startswith("sk-or-"):
    st.warning("That does not look like a valid OpenRouter key. It should start with sk-or-")
    st.stop()

engine = get_engine(api_key)
st.success(f"FAISS index ready — {engine.index.ntotal} chunks indexed across {len(SAMPLE_DOCUMENTS)} documents.")

if "history" not in st.session_state:
    st.session_state.history = []

EXAMPLE_QUESTIONS = [
    "What is RAG and how does it work?",
    "Explain the steps in a RAG pipeline",
    "What is FAISS?",
    "What is the difference between supervised and unsupervised learning?",
    "How do I use virtual environments in Python?",
    "What is temperature in LLMs?",
]

st.subheader("💬 Ask a Question")

cols = st.columns(3)
for i, q in enumerate(EXAMPLE_QUESTIONS):
    if cols[i % 3].button(q, key=f"ex_{i}", use_container_width=True):
        st.session_state.pending_question = q

question = st.chat_input("Type your question here...")
if "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")

if question:
    with st.spinner("Retrieving relevant chunks and generating answer..."):
        result = engine.generate(question)
    st.session_state.history.append({"q": question, "r": result})

for item in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(item["q"])
    with st.chat_message("assistant"):
        st.write(item["r"]["answer"])
        with st.expander("Sources and Retrieved Chunks"):
            st.markdown(f"**Sources:** {', '.join(item['r']['sources'])}")
            for i, chunk in enumerate(item["r"]["chunks"], 1):
                st.markdown(f"**Chunk {i}** (distance: `{chunk['distance']:.4f}`) from `{chunk['source']}`")
                st.text(chunk["text"][:300] + "...")
