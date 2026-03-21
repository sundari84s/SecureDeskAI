# SecureDesk AI — Dynamic Policy Document Loader
import os
import json
from typing import List
from docx import Document as DocxDocument
from rag.knowledge_base import Document, AccessLevel, KBType
from app.config import POLICIES_DIR


def load_policy_documents() -> List[Document]:
    """
    Dynamically loads all .docx policy documents from data/policies/.
    Each .docx file must have a matching .json sidecar file
    containing RBAC metadata.

    Returns list of Document objects ready for FAISS indexing.
    """
    documents = []

    if not os.path.exists(POLICIES_DIR):
        print(f"[INFO] Policies directory not found: {POLICIES_DIR}")
        return documents

    # Find all .docx files in policies directory
    docx_files = [
        f for f in os.listdir(POLICIES_DIR)
        if f.endswith(".docx")
    ]

    if not docx_files:
        print(f"[INFO] No .docx files found in {POLICIES_DIR}")
        return documents

    for docx_filename in docx_files:
        docx_path = os.path.join(POLICIES_DIR, docx_filename)
        json_path = docx_path.replace(".docx", ".json")

        # Check sidecar JSON exists
        if not os.path.exists(json_path):
            print(f"[WARN] No sidecar .json found for {docx_filename} — skipping")
            continue

        # Load sidecar metadata
        try:
            with open(json_path, "r") as f:
                metadata = json.load(f)
        except Exception as e:
            print(f"[ERROR] Could not load metadata {json_path}: {e}")
            continue

        # Extract text from .docx
        try:
            chunks = _extract_chunks(docx_path)
        except Exception as e:
            print(f"[ERROR] Could not read {docx_path}: {e}")
            continue

        if not chunks:
            print(f"[WARN] No text extracted from {docx_filename} — skipping")
            continue

        # Create Document objects from chunks
        base_doc_id = metadata.get("doc_id", docx_filename.replace(".docx", ""))
        access_level = AccessLevel(metadata.get("access_level", "internal"))
        kb_type      = KBType(metadata.get("kb_type", "private"))
        department   = metadata.get("department", "it")
        tags         = metadata.get("tags", [])
        source       = metadata.get("source", docx_path)

        for i, chunk in enumerate(chunks):
            doc_id = f"{base_doc_id}-{i+1}" if len(chunks) > 1 else base_doc_id
            doc = Document(
                doc_id       = doc_id,
                content      = chunk,
                access_level = access_level,
                department   = department,
                kb_type      = kb_type,
                source       = source,
                tags         = tags,
            )
            documents.append(doc)

        print(f"[INFO] Loaded {docx_filename} — "
              f"{len(chunks)} chunk(s) — "
              f"level={access_level.value} "
              f"dept={department}")

    print(f"[INFO] Total policy documents loaded: {len(documents)}")
    return documents


def _extract_chunks(docx_path: str,
                    max_chunk_size: int = 3000) -> List[str]:
    """
    Extract text from a .docx file and split into chunks.
    Splits on Heading 1 and Heading 2 styles first.
    Falls back to character-based chunking if needed.

    Returns list of text chunks.
    """
    doc = DocxDocument(docx_path)
    chunks    = []
    current   = []
    current_len = 0

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        # Start new chunk on headings
        is_heading = para.style.name.startswith("Heading")
        if is_heading and current:
            chunk = "\n".join(current).strip()
            if chunk:
                # Split oversized chunks
                chunks.extend(_split_long_chunk(chunk, max_chunk_size))
            current     = []
            current_len = 0

        current.append(text)
        current_len += len(text)

        # Split if chunk is getting too large
        if current_len >= max_chunk_size:
            chunk = "\n".join(current).strip()
            chunks.extend(_split_long_chunk(chunk, max_chunk_size))
            current     = []
            current_len = 0

    # Add final chunk
    if current:
        chunk = "\n".join(current).strip()
        if chunk:
            chunks.extend(_split_long_chunk(chunk, max_chunk_size))

    return [c for c in chunks if len(c) > 50]


def _split_long_chunk(text: str, max_size: int) -> List[str]:
    """
    Split a text chunk that exceeds max_size into
    smaller pieces at sentence boundaries.
    """
    if len(text) <= max_size:
        return [text]

    chunks = []
    sentences = text.replace("\n", " ").split(". ")
    current = []
    current_len = 0

    for sentence in sentences:
        current.append(sentence)
        current_len += len(sentence)
        if current_len >= max_size:
            chunks.append(". ".join(current).strip())
            current     = []
            current_len = 0

    if current:
        chunks.append(". ".join(current).strip())

    return [c for c in chunks if len(c) > 50]


