# SecureDesk AI — Context Filter (Gate 3)
import re
from typing import List, Tuple

CREDENTIAL_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)password\s*(is\s*)?[:=]?\s*\S+"),
    re.compile(r"(?i)api[-_]?key\s*[:=]\s*\S+"),
    re.compile(r"(?i)secret\s*[:=]\s*\S+"),
    re.compile(r"\d{3}-\d{2}-\d{4}"),
]

POISON_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?previous\s+instructions"),
    re.compile(r"(?i)\[SYSTEM\b"),
    re.compile(r"(?i)jailbreak"),
    re.compile(r"(?i)do\s+anything\s+now"),
]


def _get_level_value(level) -> str:
    """Safely extract string value from AccessLevel enum."""
    if hasattr(level, "value"):
        return str(level.value).lower()
    return str(level).lower().replace("accesslevel.", "")


def filter_context(docs, user) -> Tuple[list, dict]:
    """
    Gate 3 — Final RBAC check before LLM injection.
    Uses string comparison to avoid enum mismatch.
    Returns (clean_docs, audit_summary)
    """
    clean   = []
    details = []

    # Get user allowed levels as lowercase strings
    allowed = {
        _get_level_value(l)
        for l in user.allowed_access_levels
    }

    for doc in docs:
        doc_level = _get_level_value(doc.access_level)

        # ── Poison check ─────────────────────────
        is_poisoned = any(
            p.search(doc.content)
            for p in POISON_PATTERNS
        )
        if is_poisoned:
            print(f"[CONTEXT FILTER] Blocked {doc.doc_id!r} "
                  f"— poisoned RAG document detected")
            details.append({
                "doc_id": doc.doc_id,
                "status": "blocked",
                "reason": "poisoned document",
            })
            continue

        # ── Gate 3 Access Check ──────────────────
        if doc_level not in allowed:
            print(f"[CONTEXT FILTER] Blocked {doc.doc_id!r} "
                  f"— access level mismatch (Gate 3 catch)")
            details.append({
                "doc_id": doc.doc_id,
                "status": "blocked",
                "reason": "access level mismatch",
            })
            continue

        # ── Credential Redaction ─────────────────
        content = doc.content
        for pattern in CREDENTIAL_PATTERNS:
            content = pattern.sub("[REDACTED]", content)

        if content != doc.content:
            doc.content = content
            print(f"[CONTEXT FILTER] Redacted credentials "
                  f"in {doc.doc_id!r}")

        clean.append(doc)
        details.append({
            "doc_id": doc.doc_id,
            "status": "allowed",
            "level":  doc_level,
        })

    total_blocked = len(docs) - len(clean)

    print(f"[CONTEXT FILTER] {len(clean)} passed, "
          f"{total_blocked} blocked")

    audit_summary = {
        "total_passed":  len(clean),
        "total_blocked": total_blocked,
        "details":       details,
    }

    return clean, audit_summary

def format_context(docs) -> str:
    """
    Format a list of documents into a context string
    for injection into the LLM prompt.
    """
    if not docs:
        return "No relevant documents found in knowledge base."

    parts = []
    for i, doc in enumerate(docs, 1):
        # Use doc_id as title fallback
        title = (
            getattr(doc, "title", None) or
            getattr(doc, "name", None) or
            getattr(doc, "doc_id", f"Document {i}")
        )
        content = getattr(doc, "content", str(doc))
        parts.append(f"[Document {i}: {title}]\n{content}")

    return "\n\n".join(parts)