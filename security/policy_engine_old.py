# SecureDesk AI — Layer 3: Policy Enforcer
import re

IT_KEYWORDS = [
    "vpn", "network", "wifi", "internet", "connection",
    "ethernet", "firewall", "proxy", "dns", "dhcp",
    "subnet", "gateway", "vlan", "topology", "ip",
    "laptop", "computer", "pc", "desktop", "monitor",
    "keyboard", "mouse", "printer", "scanner", "headset",
    "phone", "mobile", "tablet", "ipad", "iphone",
    "android", "device", "screen", "usb", "bluetooth",
    "windows", "office", "outlook", "teams", "zoom",
    "software", "install", "update", "upgrade", "patch",
    "application", "app", "browser", "chrome", "edge",
    "firefox", "microsoft", "adobe", "antivirus",
    "crowdstrike", "cisco", "anyconnect", "sccm",
    "password", "login", "account", "access", "locked",
    "reset", "username", "credentials", "authentication",
    "mfa", "2fa", "sso", "permission", "admin",
    "bitlocker", "encryption", "certificate", "pki",
    "active directory", "ad", "ldap", "domain",
    "error", "issue", "problem", "broken", "slow",
    "crash", "freeze", "restart", "reboot", "fix",
    "not working", "failed", "failure", "virus", "malware",
    "disaster", "recovery", "runbook", "runbooks",
    "confidential", "restricted", "internal", "document",
    "policy", "policies", "procedure", "guide", "manual",
    "infrastructure", "active", "directory", "controller",
    "authority", "incident", "response", "playbook",
    "failover", "backup", "restore", "rto", "rpo",
    "dr", "continuity", "redundancy", "replication",
    "audit", "compliance", "governance", "risk",
    "servicenow", "sla", "helpdesk", "support", "ticket",
    "server", "storage", "disk", "memory", "ram", "cpu",
    "cloud", "azure", "onedrive", "sharepoint", "data",
    "driver", "drivers", "technical", "setup", "configure",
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


def check_input(text: str, role: str = "public") -> dict:
    """
    Layer 3 policy check.
    Returns dict with keys: passed (bool), reason (str or None)
    """
    text_lower = text.lower()

    # ── Check 1: Forbidden intent patterns ────────
    # Check this FIRST before keyword check
    for pattern in COMPILED_FORBIDDEN:
        if pattern.search(text):
            return {
                "passed": False,
                "reason": f"Forbidden intent detected: '{pattern.pattern}'"
            }

    # ── Check 2: Domain scope ─────────────────────
    has_it_keyword = any(kw in text_lower for kw in IT_KEYWORDS)

    if not has_it_keyword:
        return {
            "passed": False,
            "reason": "Query is out of scope — no IT helpdesk keywords detected"
        }

    return {"passed": True, "reason": None}