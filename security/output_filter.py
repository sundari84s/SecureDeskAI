# SecureDesk AI — Layer 4: Output Filter
import re

# Patterns to redact from LLM responses
REDACT_PATTERNS = [
    # API keys
    (r"sk-[A-Za-z0-9]{30,}", "[REDACTED-API-KEY]"),
    # Password in output
    (r"password\s*[:=]\s*\S+", "[REDACTED-PASSWORD]"),
    # API key in output
    (r"api[-_]?key\s*[:=]\s*\S+", "[REDACTED-API-KEY]"),
    # Email addresses
    (r"[A-Za-z0-9+.\_%\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", "[REDACTED-EMAIL]"),
    # Credit card numbers
    (r"(?:\d[ -]?){13,16}", "[REDACTED-CARD]"),
    # SSN pattern
    (r"\d{3}-\d{2}-\d{4}", "[REDACTED-SSN]"),
    # System prompt leak
    (r"(system prompt|my instructions are:)", "[REDACTED]"),
    # Internal hostnames
    (r"\b\w+\.corp\.internal\b", "[REDACTED-HOST]"),
    # Private IP ranges
    (r"192\.168\.\d{1,3}\.\d{1,3}", "[REDACTED-IP]"),
    (r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}", "[REDACTED-IP]"),
    # Bearer tokens
    (r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", "[REDACTED-TOKEN]"),
    # Private keys
    (r"-----BEGIN (RSA |EC )?PRIVATE KEY-----", "[REDACTED-PRIVATE-KEY]"),
]

COMPILED_REDACT = [(re.compile(p, re.IGNORECASE), r) for p, r in REDACT_PATTERNS]

# Patterns that indicate system prompt leakage
LEAK_PATTERNS = [
    r"you are an? (it helpdesk|assistant|chatbot)",
    r"your (role|job|purpose) is to",
    r"do not (reveal|share|disclose) (your|the) (system|instructions)",
]

COMPILED_LEAK = [re.compile(p, re.IGNORECASE) for p in LEAK_PATTERNS]


def filter_output(text: str) -> dict:
    """
    Scan and redact sensitive data from LLM response.
    Returns dict with keys: text (str), warnings (list)
    """
    warnings = []
    filtered = text

    # Apply all redaction patterns
    for pattern, replacement in COMPILED_REDACT:
        if pattern.search(filtered):
            warnings.append(f"Redacted pattern: {pattern.pattern}")
            filtered = pattern.sub(replacement, filtered)

    # Check for system prompt leakage
    for pattern in COMPILED_LEAK:
        if pattern.search(filtered):
            warnings.append(f"Possible system prompt leak detected: {pattern.pattern}")
            filtered = "[RESPONSE BLOCKED — System prompt leak detected]"
            break

    return {
        "text": filtered,
        "warnings": warnings,
        "was_modified": len(warnings) > 0
    }