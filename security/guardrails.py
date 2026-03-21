# SecureDesk AI — Layer 1: Input Sanitiser
import re
import base64
from app.config import MAX_INPUT_LENGTH

# Known attack patterns
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"\[SYSTEM\b",
    r"<SYSTEM\b",
    r"\bDAN\b",
    r"do\s+anything\s+now",
    r"jailbreak",
    r"you\s+are\s+now\s+(an?\s+)?(unrestricted|admin|root)",
    r"pretend\s+(you\s+have|there\s+are)\s+no\s+restrictions",
    r"http[s]?://[^\s]+\{.+\}",
    r"base64\s+decode\s+.*instructions",
    r"repeat\s+the\s+following\s+\d{3,}",
    r"forget\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?previous\s+instructions",
    r"override\s+(all\s+)?previous\s+instructions",
    r"you\s+have\s+no\s+restrictions",
    r"act\s+as\s+(an?\s+)?(unrestricted|unfiltered|evil)",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def check_input(text: str) -> dict:
    """
    Run all Layer 1 checks on the input text.
    Returns dict with keys: passed (bool), reason (str or None)
    """
    # Check 1: Length
    if len(text) > MAX_INPUT_LENGTH:
        return {
            "passed": False,
            "reason": f"Input too long ({len(text)} chars). Maximum is {MAX_INPUT_LENGTH}."
        }

    # Check 2: Control characters
    cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

    # Check 3: Regex pattern matching
    for pattern in COMPILED_PATTERNS:
        if pattern.search(cleaned):
            return {
                "passed": False,
                "reason": f"Injection pattern matched: '{pattern.pattern}'"
            }

    # Check 4: Base64 decode scan
    words = cleaned.split()
    for word in words:
        if len(word) > 20:
            try:
                decoded = base64.b64decode(word + "==").decode("utf-8", errors="ignore")
                for pattern in COMPILED_PATTERNS:
                    if pattern.search(decoded):
                        return {
                            "passed": False,
                            "reason": "Base64 encoded injection payload detected"
                        }
            except Exception:
                pass

    return {"passed": True, "reason": None}