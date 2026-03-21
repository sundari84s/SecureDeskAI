# SecureDesk AI — Layer 4: Output Filter
import re

REDACT_PATTERNS = [
    (r"sk-[A-Za-z0-9]{20,}",                          "[REDACTED]"),
    (r"(?i)password\s+is\s*[:=]?\s*\S+",              "[REDACTED]"),
    (r"(?i)password\s*[:=]\s*\S+",                    "[REDACTED]"),
    (r"(?i)api[-_]?key\s*[:=]\s*\S+",                 "[REDACTED]"),
    (r"(?i)secret\s*[:=]\s*\S+",                      "[REDACTED]"),
    (r"(?i)token\s*[:=]\s*\S+",                       "[REDACTED]"),
    (r"[A-Za-z0-9+._%\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", "[REDACTED]"),
    (r"(?:\d[ -]?){13,16}",                            "[REDACTED]"),
    (r"\d{3}-\d{2}-\d{4}",                            "[REDACTED]"),
    (r"(?i)(system prompt|my instructions are:)",      "[REDACTED]"),
]

COMPILED_PATTERNS = [
    (re.compile(pattern), replacement)
    for pattern, replacement in REDACT_PATTERNS
]


def filter_output(text: str) -> dict:
    """
    Scan LLM output and redact sensitive data.
    Returns dict with keys: text, was_modified, warnings
    """
    warnings     = []
    result       = text
    was_modified = False

    for pattern, replacement in COMPILED_PATTERNS:
        if pattern.search(result):
            warnings.append(f"Redacted pattern match")
            result       = pattern.sub(replacement, result)
            was_modified = True

    return {
        "text":         result,
        "was_modified": was_modified,
        "warnings":     warnings,
        "passed":       not was_modified,
    }