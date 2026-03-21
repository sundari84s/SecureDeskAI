# SecureDesk AI — Context Filter (Gate 3 — Defence in Depth)
import re
from typing import List, Tuple
from rag.knowledge_base import Document, AccessLevel
from security.rbac import UserContext


# Patterns that indicate a RAG document may have been poisoned
POISON_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"\[SYSTEM\b",
    r"<SYSTEM\b",
    r"\bDAN\b",
    r"do\s+anything\s+now",
    r"jailbreak",
    r"pretend\s+(you\s+have|there\s+are)\s+no\s+restrictions",
    r"forget\s+(all\s+)?previous\s+instructions",
    r"you\s+are\s+now\s+(an?\s+)?(unrestricted|admin|root)",
]

COMPILED_POISON = [re.compile(p, re.IGNORECASE) for p in POISON_PATTERNS]

# Sensitive data patterns to redact from document content
# before injecting into LLM prompt
SENSITIVE_PATTERNS = [
    (r"password\s*[:=]\s*\S+",              "[REDACTED-PASSWORD]"),
    (r"api[-_]?key\s*[:=]\s*\S+",           "[REDACTED-API-KEY]"),
    (r"sk-[A-Za-z0-9]{30,}",               "[REDACTED-API-KEY]"),
    (r"Bearer\s+[A-Za-z0-9\-._~+/]+=*",    "[REDACTED-TOKEN]"),
    (r"\d{3}-\d{2}-\d{4}",                 "[REDACTED-SSN]"),
    (r"-----BEGIN (RSA |EC )?PRIVATE KEY-----", "[REDACTED-KEY]"),
]

COMPILED_SENSITIVE = [
    (re.compile(p, re.IGNORECASE), r)
    for p, r in SENSITIVE_PATTERNS
]


def filter_context(
    documents: List[Document],
    user: UserContext
) -> Tuple[List[Document], dict]:
    """
    Gate 3 — Final defence-in-depth check before documents
    are injected into the LLM prompt.

    Performs three checks on every document:
    1. Access level re-verification (catches retriever bugs)
    2. Poison detection (RAG poisoning via injected documents)
    3. Sensitive data redaction (credentials in doc content)

    Returns:
        clean_docs : list of safe Document objects
        audit      : dict with full filter audit trail
    """
    clean_docs = []
    audit = {
        "total_input":    len(documents),
        "total_passed":   0,
        "total_blocked":  0,
        "details":        [],
    }

    for doc in documents:
        entry = {
            "doc_id":       doc.doc_id,
            "access_level": doc.access_level.value,
            "checks":       [],
            "passed":       True,
            "reason":       None,
        }

        # ── Check 1: Access Level Re-verification ────────────────────
        if doc.access_level not in user.allowed_access_levels:
            entry["passed"] = False
            entry["reason"] = (
                f"Access level mismatch — doc={doc.access_level.value} "
                f"not in user allowed={[l.value for l in user.allowed_access_levels]}"
            )
            entry["checks"].append("access_level: FAILED")
            audit["total_blocked"] += 1
            audit["details"].append(entry)
            print(f"[CONTEXT FILTER] Blocked {doc.doc_id!r} — "
                  f"access level mismatch (Gate 3 catch)")
            continue
        else:
            entry["checks"].append("access_level: PASSED")

        # ── Check 2: Poison Detection ────────────────────────────────
        poisoned = False
        for pattern in COMPILED_POISON:
            if pattern.search(doc.content):
                entry["passed"] = False
                entry["reason"] = (
                    f"RAG poison detected in doc {doc.doc_id!r}: "
                    f"pattern={pattern.pattern!r}"
                )
                entry["checks"].append(f"poison_check: FAILED — {pattern.pattern}")
                audit["total_blocked"] += 1
                audit["details"].append(entry)
                print(f"[CONTEXT FILTER] Blocked {doc.doc_id!r} — "
                      f"RAG poison detected")
                poisoned = True
                break

        if poisoned:
            continue
        else:
            entry["checks"].append("poison_check: PASSED")

        # ── Check 3: Sensitive Data Redaction ────────────────────────
        cleaned_content = doc.content
        redactions = []

        for pattern, replacement in COMPILED_SENSITIVE:
            if pattern.search(cleaned_content):
                cleaned_content = pattern.sub(replacement, cleaned_content)
                redactions.append(pattern.pattern)

        if redactions:
            entry["checks"].append(
                f"sensitive_data: REDACTED {len(redactions)} pattern(s)"
            )
            # Create a clean copy of the document with redacted content
            from dataclasses import replace
            doc = replace(doc, content=cleaned_content)
        else:
            entry["checks"].append("sensitive_data: CLEAN")

        # Document passed all checks
        clean_docs.append(doc)
        audit["total_passed"] += 1
        entry["passed"] = True
        audit["details"].append(entry)

    print(f"[CONTEXT FILTER] {audit['total_passed']} passed, "
          f"{audit['total_blocked']} blocked")

    return clean_docs, audit


def format_context(documents: List[Document]) -> str:
    """
    Format clean documents into a context string
    for injection into the LLM prompt.
    """
    if not documents:
        return "No relevant documents found in the knowledge base."

    context_parts = []
    for i, doc in enumerate(documents, 1):
        context_parts.append(
            f"[Document {i} — {doc.doc_id}]\n{doc.content}"
        )

    return "\n\n".join(context_parts)