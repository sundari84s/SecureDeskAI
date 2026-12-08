## Installation and Setup

SecureDeskAI supports three execution modes, depending on the available environment.

### 1. Recommended installation – Enhanced mode

Install the dependencies for the Gradio interface, machine learning, semantic search and vector retrieval.

```bash
pip install gradio datasets huggingface-hub sentence-transformers scikit-learn numpy torch faiss-cpu
```

Run the application:

```bash
python app.py
```

### 2. Minimal installation

Install Gradio for the web interface:

```bash
pip install gradio
```

### 3. Zero-install mode

The project also provides a pure-Python fallback using built-in libraries for TF-IDF retrieval, cosine similarity classification and security guardrails.

No external packages are required for this mode, provided the relevant fallback code paths are used.

Run:

```bash
python app.py
```

Run the tests:

```bash
python tests/test_all.py
```

### Dependency overview

| Package | Purpose |
|---|---|
| Gradio | Web interface |
| Datasets | Hugging Face dataset loading |
| Hugging Face Hub | Model and dataset access |
| Sentence Transformers | Semantic embeddings |
| Scikit-learn | Machine learning classifiers |
| NumPy | Numerical operations |
| PyTorch | Machine learning framework |
| FAISS CPU | Vector similarity search |

**Note:** Enhanced mode requires the relevant dependencies. Zero-install mode uses the project's fallback implementations and does not provide every enhanced feature.
