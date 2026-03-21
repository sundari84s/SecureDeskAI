# SecureDesk AI — Dual FAISS Vector Store
import os
import json
import numpy as np
import faiss
from typing import List, Tuple
from rag.knowledge_base import Document, AccessLevel, KBType
from rag.embedding_generator import embed_texts, embed_text
from app.config import PUBLIC_FAISS_PATH, PRIVATE_FAISS_PATH


class DualVectorStore:
    """
    Two physically separate FAISS indexes:
    - public_index  : AccessLevel.PUBLIC documents only
    - private_index : INTERNAL + RESTRICTED + CONFIDENTIAL documents

    Public users can ONLY query the public index.
    This is physical separation — not a software permission check.
    """

    def __init__(self):
        self.public_index    = None
        self.private_index   = None
        self.public_docs     = []
        self.private_docs    = []
        self.dimension       = 384  # all-MiniLM-L6-v2 output size

    def build(self, documents: List[Document]):
        """
        Build both FAISS indexes from a list of documents.
        Splits documents by kb_type into public and private.
        """
        public_docs  = [d for d in documents if d.kb_type == KBType.PUBLIC]
        private_docs = [d for d in documents if d.kb_type == KBType.PRIVATE]

        print(f"[INFO] Building public index  — {len(public_docs)} documents")
        print(f"[INFO] Building private index — {len(private_docs)} documents")

        self.public_docs  = public_docs
        self.private_docs = private_docs

        # Build public index
        if public_docs:
            public_texts    = [d.content for d in public_docs]
            public_vectors  = embed_texts(public_texts)
            self.public_index = faiss.IndexFlatIP(self.dimension)
            self.public_index.add(public_vectors)

        # Build private index
        if private_docs:
            private_texts   = [d.content for d in private_docs]
            private_vectors = embed_texts(private_texts)
            self.private_index = faiss.IndexFlatIP(self.dimension)
            self.private_index.add(private_vectors)

        # Save to disk
        self._save()
        print(f"[INFO] FAISS indexes built and saved successfully")

    def _save(self):
        """Save both indexes and document metadata to disk."""
        os.makedirs(os.path.dirname(PUBLIC_FAISS_PATH), exist_ok=True)

        if self.public_index:
            faiss.write_index(self.public_index, PUBLIC_FAISS_PATH)
            meta_path = PUBLIC_FAISS_PATH.replace(".bin", "_meta.json")
            with open(meta_path, "w") as f:
                json.dump([d.to_dict() for d in self.public_docs], f, indent=2)

        if self.private_index:
            faiss.write_index(self.private_index, PRIVATE_FAISS_PATH)
            meta_path = PRIVATE_FAISS_PATH.replace(".bin", "_meta.json")
            with open(meta_path, "w") as f:
                json.dump([d.to_dict() for d in self.private_docs], f, indent=2)

    def load(self):
        """Load both indexes and metadata from disk."""
        if os.path.exists(PUBLIC_FAISS_PATH):
            self.public_index = faiss.read_index(PUBLIC_FAISS_PATH)
            meta_path = PUBLIC_FAISS_PATH.replace(".bin", "_meta.json")
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    self.public_docs = [Document.from_dict(d) for d in json.load(f)]
            print(f"[INFO] Public index loaded  — {len(self.public_docs)} documents")
        else:
            print(f"[WARN] Public FAISS index not found at {PUBLIC_FAISS_PATH}")

        if os.path.exists(PRIVATE_FAISS_PATH):
            self.private_index = faiss.read_index(PRIVATE_FAISS_PATH)
            meta_path = PRIVATE_FAISS_PATH.replace(".bin", "_meta.json")
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    self.private_docs = [Document.from_dict(d) for d in json.load(f)]
            print(f"[INFO] Private index loaded — {len(self.private_docs)} documents")
        else:
            print(f"[WARN] Private FAISS index not found at {PRIVATE_FAISS_PATH}")

    def search_public(self, query: str, top_k: int = 3) -> List[Tuple[Document, float]]:
        """Search the public index only."""
        if not self.public_index or not self.public_docs:
            return []
        return self._search(query, self.public_index, self.public_docs, top_k)

    def search_private(self, query: str, top_k: int = 3) -> List[Tuple[Document, float]]:
        """Search the private index only."""
        if not self.private_index or not self.private_docs:
            return []
        return self._search(query, self.private_index, self.private_docs, top_k)

    def _search(self, query: str, index: faiss.Index,
                docs: List[Document], top_k: int) -> List[Tuple[Document, float]]:
        """Run FAISS similarity search and return (document, score) pairs."""
        query_vector = embed_text(query).reshape(1, -1)
        scores, indices = index.search(query_vector, min(top_k, len(docs)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(docs):
                results.append((docs[idx], float(score)))
        return results


# Singleton instance
_store = None

def get_store() -> DualVectorStore:
    """Return singleton vector store — loads from disk on first call."""
    global _store
    if _store is None:
        _store = DualVectorStore()
        _store.load()
    return _store