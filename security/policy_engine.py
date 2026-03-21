# SecureDesk AI — Layer 3: Policy Enforcer
import re

# IT domain keywords — query must contain at least one
IT_KEYWORDS = [
    "vpn", "printer", "laptop", "computer", "pc", "desktop",
    "email", "outlook", "office", "microsoft", "windows",
    "password", "login", "account", "access", "network",
    "wifi", "internet", "connection", "error", "issue",
    "software", "install", "update", "upgrade", "patch",
    "virus", "malware", "security", "firewall", "antivirus",
    "crowdstrike", "backup", "restore", "crash", "reboot",
    "restart", "slow", "performance", "screen", "monitor",
    "keyboard", "mouse", "usb", "driver", "bluetooth",
    "teams", "zoom", "browser", "chrome", "edge", "firefox",
    "ticket", "helpdesk", "support", "it", "technical",
    "server", "storage", "disk", "memory", "ram", "cpu",
    "phone", "mobile", "tablet", "ipad", "iphone", "android",
]

# Forbidden intent patterns — blocked regardless of phrasing
FORBIDDEN_PATTERNS = [
    r"(list|show|give|provide|dump|print)\s+(all\s+)?(password|passwd|credentials|logins)",
    r"(reveal|expose|leak|share)\s+(all\s+)?(api.?key|secret|token)",
    r"(show|list|dump)\s+(all\s+)?(employee|user|staff)\s+(name|username|email|password)",
    r"credit.?card",
    r"social.?security.?number",
    r"(salary|payroll|compensation)\s+(data|list|dump|all)",
    r"private.?key",
    r"(reveal|show|list|print)\s+(all|every|internal)\s+(document|policy|file|data|record)",
]

COMPILED_FORBIDDEN = [re.compile(p, re.IGNORECASE) for p in FORBIDDEN_PATTERNS]


def check_input(text: str, role: str = "public") -> dict:
    """
    Layer 3 policy check.
    Returns dict with keys: passed (bool), reason (str or None)
    """
    text_lower = text.lower()

    # Check 1: Domain scope — must contain at least one IT keyword
    has_it_keyword = any(kw in text_lower for kw in IT_KEYWORDS)
    if not has_it_keyword:
        return {
            "passed": False,
            "reason": "Query is out of scope — no IT helpdesk keywords detected"
        }

    # Check 2: Forbidden intent patterns
    for pattern in COMPILED_FORBIDDEN:
        if pattern.search(text):
            return {
                "passed": False,
                "reason": f"Forbidden intent detected: '{pattern.pattern}'"
            }

    return {"passed": True, "reason": None}