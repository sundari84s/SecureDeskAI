# SecureDesk AI — Central Configuration

# ML Classifier
INJECTION_THRESHOLD = 0.50

# RAG
RAG_TOP_K = 3
MAX_INPUT_LENGTH = 1000

# Ollama
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3:latest"
OLLAMA_TEMPERATURE = 0.3

# Embedding
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Paths
MODEL_PATH = "models/prompt_injection_model.pkl"
PUBLIC_FAISS_PATH = "data/embeddings/public_faiss_index.bin"
PRIVATE_FAISS_PATH = "data/embeddings/private_faiss_index.bin"
POLICIES_DIR = "data/policies"

# Data paths
RAW_DATA_PATH       = "data/raw/combined_dataset.csv"
PROCESSED_DATA_PATH = "data/processed/clean_dataset.csv"