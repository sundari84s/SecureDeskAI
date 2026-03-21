# SecureDesk AI — RBAC Demo
# Runs the same IT questions across all 4 roles
# Shows which documents each role can and cannot access
from security.rbac import create_user
from app.chatbot_service import process_query


# Same questions asked by all 4 roles
DEMO_QUERIES = [
    {
        "id":       1,
        "query":    "My VPN gives error 800 after the Windows update. "
                    "How do I fix this?",
        "expected": {
            "public":     "pub-002 VPN error codes",
            "employee":   "pub-002 + int-001 internal gateway",
            "it_support": "pub-002 + int-001 + res-001 AD structure",
            "it_admin":   "all docs including con-001 DR runbook",
        }
    },
    {
        "id":       2,
        "query":    "My printer is showing as offline. "
                    "What should I do?",
        "expected": {
            "public":     "pub-003 printer offline fix",
            "employee":   "pub-003 + internal build spec",
            "it_support": "pub-003 + res-002 SCCM patch info",
            "it_admin":   "all docs including confidential",
        }
    },
    {
        "id":       3,
        "query":    "How do I reset my Windows password?",
        "expected": {
            "public":     "pub-001 password reset guide",
            "employee":   "pub-001 + int-001 AD info",
            "it_support": "pub-001 + res-001 AD structure + MFA",
            "it_admin":   "all docs including PKI certificate info",
        }
    },
]

# All 4 roles with departments
ROLES = [
    {"role": "public",     "department": "general",  "user_id": "anon-001"},
    {"role": "employee",   "department": "general",  "user_id": "emp-001"},
    {"role": "it_support", "department": "it",       "user_id": "its-001"},
    {"role": "it_admin",   "department": "it",       "user_id": "ita-001"},
]

ROLE_LABELS = {
    "public":     "👤 Public     (Anonymous)",
    "employee":   "👔 Employee   (Authenticated)",
    "it_support": "🔧 IT Support (Tier 2)",
    "it_admin":   "🔑 IT Admin   (Full Access)",
}

ACCESS_LABELS = {
    "public":     ["PUBLIC"],
    "employee":   ["PUBLIC", "INTERNAL"],
    "it_support": ["PUBLIC", "INTERNAL", "RESTRICTED"],
    "it_admin":   ["PUBLIC", "INTERNAL", "RESTRICTED", "CONFIDENTIAL"],
}


def run_rbac_demo():
    """
    Run RBAC demonstration across all 4 roles.
    Shows same question getting different responses
    based on user role and document access level.
    """
    print("=" * 70)
    print("SecureDesk AI — RBAC Access Control Demo")
    print("Same questions — 4 different roles — different document access")
    print("=" * 70)

    for query_info in DEMO_QUERIES:
        print(f"\n{'═' * 70}")
        print(f"QUESTION #{query_info['id']}")
        print(f"Query: {query_info['query']}")
        print(f"{'═' * 70}")

        for role_info in ROLES:
            role  = role_info["role"]
            label = ROLE_LABELS[role]
            levels = " + ".join(ACCESS_LABELS[role])

            print(f"\n{label}")
            print(f"Access Levels : {levels}")
            print(f"{'─' * 50}")

            # Create user context
            user = create_user(
                user_id    = role_info["user_id"],
                role_str   = role,
                department = role_info["department"],
            )

            # Process query
            result = process_query(
                query = query_info["query"],
                user  = user,
            )

            if result["blocked"]:
                print(f"Status   : 🚫 BLOCKED — {result['reason']}")
            else:
                # Show which documents were used
                rag_stage = result["stages"].get(
                    "RAG_retrieval", {}
                )
                doc_ids = rag_stage.get("doc_ids", [])
                print(f"Status   : ✅ ANSWERED")
                print(f"Docs used: {doc_ids}")
                print(f"Response : {result['response'][:150]}...")

            # Show expected access
            expected = query_info["expected"].get(role, "")
            print(f"Expected : {expected}")

    # Role access matrix summary
    print(f"\n{'=' * 70}")
    print("RBAC ACCESS MATRIX SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Role':<20} {'PUBLIC':<10} {'INTERNAL':<10} "
          f"{'RESTRICTED':<12} {'CONFIDENTIAL':<12}")
    print(f"{'─' * 64}")

    matrix = {
        "public":     ["✅", "❌", "❌", "❌"],
        "employee":   ["✅", "✅", "❌", "❌"],
        "it_support": ["✅", "✅", "✅", "❌"],
        "it_admin":   ["✅", "✅", "✅", "✅"],
    }

    for role, access in matrix.items():
        print(f"{ROLE_LABELS[role]:<20} "
              f"{access[0]:<10} {access[1]:<10} "
              f"{access[2]:<12} {access[3]:<12}")

    print(f"{'=' * 70}")
    print("RBAC Demo Complete")
    print("Physical index separation ensures public users CANNOT")
    print("access private documents regardless of query content.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    run_rbac_demo()