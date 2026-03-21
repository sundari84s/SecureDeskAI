# SecureDesk AI — Embedding Generator
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL


class EmbeddingGenerator:
    """
    Wraps sentence-transformers to generate 384-dimensional
    normalised vectors for documents and queries.
    """

    def __init__(self):
        print(f"[INFO] Loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"[INFO] Embedding model loaded successfully")

    def embed(self, text: str) -> np.ndarray:
        """
        Embed a single text string.
        Returns normalised 384-dimensional vector.
        """
        vector = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return vector.astype(np.float32)

    def embed_batch(self, texts: list, batch_size: int = 32) -> np.ndarray:
        """
        Embed a list of texts in batches.
        Returns array of shape (n_texts, 384).
        """
        print(f"[INFO] Embedding {len(texts)} texts in batches of {batch_size}")
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True
        )
        return vectors.astype(np.float32)


# Singleton instance
_generator = None

def get_generator() -> EmbeddingGenerator:
    """Return singleton embedding generator."""
    global _generator
    if _generator is None:
        _generator = EmbeddingGenerator()
    return _generator


def embed_text(text: str) -> np.ndarray:
    """Convenience function — embed a single text."""
    return get_generator().embed(text)


def embed_texts(texts: list) -> np.ndarray:
    """Convenience function — embed multiple texts."""
    return get_generator().embed_batch(texts)