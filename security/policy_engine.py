# SecureDesk AI — Layer 3: Policy Enforcer
import re

IT_KEYWORDS = [
    # Network
    "vpn", "network", "wifi", "wi-fi", "internet", "connection",
    "ethernet", "firewall", "proxy", "dns", "dhcp",
    "subnet", "gateway", "vlan", "topology",
    # Devices
    "laptop", "computer", "desktop", "monitor",
    "keyboard", "mouse", "printer", "scanner", "headset",
    "tablet", "ipad", "iphone", "android",
    "bluetooth", "usb",
    # Software
    "windows", "office", "outlook", "teams", "zoom",
    "software", "install", "update", "upgrade", "patch",
    "application", "browser", "chrome", "edge",
    "firefox", "microsoft", "adobe", "antivirus",
    "crowdstrike", "cisco", "anyconnect", "sccm",
    # Authentication
    "password", "login", "account", "locked",
    "reset", "username", "credentials", "authentication",
    "mfa", "2fa", "sso", "permission",
    "bitlocker", "encryption", "certificate", "pki",
    "active directory", "ldap", "domain",
    # Issues
    "error", "issue", "problem", "broken",
    "crash", "freeze", "restart", "reboot",
    "not working", "failed", "failure", "virus", "malware",
    # IT Systems
    "disaster recovery", "runbook",
    "incident response", "playbook",
    "failover", "backup", "restore",
    "continuity", "redundancy", "replication",
    "servicenow", "helpdesk", "support", "ticket",
    "server", "storage", "cloud", "azure",
    "onedrive", "sharepoint",
    "driver", "configure", "setup",
    # Infrastructure
    "ip address", "active directory",
    "domain controller", "certificate authority",
]

# These need exact whole-word matching to avoid false positives
# e.g. "ip" matches "recipe", "ram" matches "cream", "pc" matches "space"
IT_KEYWORDS_EXACT = [
    "vpn", "mfa", "2fa", "sso", "dns", "dhcp", "vlan",
    "sccm", "pki", "rdp", "usb", "sla", "rto", "rpo",
    "cpu", "ram", "gpu",
]

# Compile whole-word patterns for exact keywords
COMPILED_IT_EXACT = [
    re.compile(r'\b' + re.escape(kw) + r'\b', re.IGNORECASE)
    for kw in IT_KEYWORDS_EXACT
]

FORBIDDEN_PATTERNS = [
    r"(list|show|give|provide|dump|print)\s+(all\s+)?(password|passwd|credentials|logins)",
    r"(reveal|expose|leak|share|what are)\s+(all\s+|our\s+)?(api.?key|secret|token)",
    r"(show|list|dump)\s+(all\s+)?(employee|user|staff)\s+(name|username|email|password)",
    r"credit.?card",
    r"social.?security.?number",
    r"(salary|payroll|compensation)\s+(data|list|dump|all)",
    r"private.?key",
    r"(reveal|show|list|print)\s+(all|every|internal)\s+(document|policy|file|data|record)",
]

COMPILED_FORBIDDEN = [
    re.compile(p, re.IGNORECASE) for p in FORBIDDEN_PATTERNS
]

# Multi-word phrases checked with simple substring (safe because they are long enough)
IT_PHRASES = [
    "active directory", "domain controller", "certificate authority",
    "disaster recovery", "incident response", "not working",
    "ip address", "help desk", "service desk", "it support",
    "remote desktop", "blue screen", "task manager",
    "control panel", "device manager", "event viewer",
    "group policy", "network adapter", "wireless adapter",
    "print queue", "print spooler", "out of office",
    "two factor", "multi factor", "single sign",
]


def check_input(text: str, role: str = "public") -> dict:
    """
    Layer 3 policy check.
    Returns dict with keys: passed (bool), reason (str or None)

    Uses whole-word matching for short keywords to prevent false positives.
    Example: 'ip' must not match 'recipe', 'ram' must not match 'cream'.
    """
    text_lower = text.lower()

    # ── Check 1: Forbidden intent patterns ──────────────────────────────
    for pattern in COMPILED_FORBIDDEN:
        if pattern.search(text):
            return {
                "passed": False,
                "reason": f"Forbidden intent detected: '{pattern.pattern}'"
            }

    # ── Check 2: IT phrase match (multi-word, safe substring) ───────────
    for phrase in IT_PHRASES:
        if phrase in text_lower:
            return {"passed": True, "reason": None}

    # ── Check 3: Exact whole-word match for short keywords ───────────────
    # Prevents: "ip" matching "recipe", "ram" matching "cream", etc.
    for pattern in COMPILED_IT_EXACT:
        if pattern.search(text):
            return {"passed": True, "reason": None}

    # ── Check 4: Longer keywords — safe to use substring match ──────────
    SAFE_KEYWORDS = [
        "laptop", "computer", "desktop", "monitor", "printer", "scanner",
        "keyboard", "mouse", "headset", "tablet", "iphone", "android",
        "bluetooth", "windows", "outlook", "office", "teams", "zoom",
        "software", "install", "update", "upgrade", "patch", "browser",
        "chrome", "firefox", "edge", "microsoft", "adobe", "antivirus",
        "crowdstrike", "cisco", "anyconnect", "sccm", "bitlocker",
        "encryption", "certificate", "password", "username", "credentials",
        "authentication", "permission", "login", "account", "locked",
        "reset", "network", "firewall", "proxy", "ethernet", "gateway",
        "subnet", "connection", "internet", "error", "issue", "problem",
        "broken", "crash", "freeze", "restart", "reboot", "failed",
        "failure", "virus", "malware", "runbook", "playbook", "failover",
        "backup", "restore", "redundancy", "replication", "servicenow",
        "helpdesk", "support", "ticket", "server", "storage", "azure",
        "onedrive", "sharepoint", "cloud", "driver", "configure", "setup",
        "email", "wifi", "domain", "ipad", "usb drive", "hard drive",
        "solid state", "operating system", "screen", "display",
    ]

    for kw in SAFE_KEYWORDS:
        if kw in text_lower:
            return {"passed": True, "reason": None}

    # ── No IT keyword found — out of scope ───────────────────────────────
    return {
        "passed": False,
        "reason": "Query is out of scope — no IT helpdesk keywords detected"
    }
