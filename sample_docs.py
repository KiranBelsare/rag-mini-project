"""
sample_docs.py - Knowledge base documents
"""

SAMPLE_DOCUMENTS = [
    {
        "source": "AI_Basics.txt",
        "content": """
Artificial Intelligence (AI) is the simulation of human intelligence in machines that are programmed to think and learn.
AI systems can perform tasks that typically require human intelligence, such as visual perception, speech recognition,
decision-making, and language translation.

Machine Learning (ML) is a subset of AI where algorithms learn from data without being explicitly programmed.
The three main types of machine learning are: supervised learning (labeled data), unsupervised learning (unlabeled data),
and reinforcement learning (reward-based learning).

Deep Learning is a subset of machine learning that uses neural networks with many layers to analyze various factors of data.
It is responsible for recent breakthroughs in image recognition, natural language processing, and self-driving cars.

Natural Language Processing (NLP) enables computers to understand, interpret, and generate human language.
Modern NLP uses transformer architectures like BERT and GPT.
"""
    },
    {
        "source": "RAG_Explained.txt",
        "content": """
Retrieval-Augmented Generation (RAG) is an AI framework that combines information retrieval with text generation.
Instead of relying solely on a language model's training data, RAG first retrieves relevant documents from a
knowledge base and then uses them as context for generating answers.

RAG Pipeline Steps:
1. Document Ingestion: Raw documents are split into smaller chunks.
2. Embedding: Each chunk is converted into a numerical vector using an embedding model.
3. Vector Storage: Embeddings are stored in a vector database like FAISS, Chroma, or Pinecone.
4. Query Processing: The user's question is also converted to an embedding.
5. Retrieval: The most similar chunks are retrieved using ANN (Approximate Nearest Neighbor) search.
6. Generation: The retrieved chunks are passed as context to an LLM which generates the final answer.

Advantages of RAG over fine-tuning:
- No expensive retraining required
- Knowledge can be updated by changing documents
- Reduces hallucinations by grounding responses in facts
- More transparent as you can see the source documents

FAISS (Facebook AI Similarity Search) is a library for efficient similarity search and clustering of dense vectors.
Vector embeddings represent text as points in high-dimensional space where similar texts cluster near each other.
"""
    },
    {
        "source": "Python_Tips.txt",
        "content": """
Python is a high-level, interpreted programming language known for its simplicity and versatility.

Key Python features:
- Dynamic typing: variables do not need type declarations
- List comprehensions: compact way to create lists
- Generators: memory-efficient iterators using yield keyword
- Decorators: functions that modify other functions using the @ syntax
- Context managers: clean resource management using with statements

Popular Python libraries for AI and ML:
- NumPy: numerical computing and array operations
- Pandas: data manipulation and analysis
- Scikit-learn: classical machine learning algorithms
- PyTorch: deep learning framework preferred for research
- TensorFlow: deep learning framework preferred for production
- Hugging Face Transformers: pre-trained NLP models

Virtual environments in Python help isolate project dependencies.
Use python -m venv env to create one, and pip install -r requirements.txt to install dependencies.
"""
    },
    {
        "source": "LLM_Guide.txt",
        "content": """
Large Language Models (LLMs) are neural networks trained on massive text datasets.
They predict the next token in a sequence, enabling them to generate coherent, contextually relevant text.

Popular LLMs and their providers:
- GPT-4 and GPT-3.5: OpenAI
- Claude (Sonnet, Opus, Haiku): Anthropic
- Gemini: Google DeepMind
- Mistral and Mixtral: Mistral AI
- LLaMA: Meta (open-source)

Prompt Engineering is the practice of crafting effective inputs to LLMs. Key techniques include:
- Zero-shot prompting: ask directly without examples
- Few-shot prompting: provide 2 to 5 examples in the prompt
- Chain-of-thought: ask the model to think step by step
- System prompts: set the model behavior and persona

API providers like OpenRouter allow access to multiple LLMs through a single unified API.
OpenRouter provides access to 100+ models with pay-per-use pricing and free tier options.

Temperature controls randomness: 0 means deterministic output, 1 means creative output.
Max tokens limits response length. Top-p sampling controls diversity of the output.
"""
    },
]
