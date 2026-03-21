# SecureDesk AI — RBAC-Aware Retriever
from typing import List, Tuple
from rag.knowledge_base import Document, AccessLevel, KBType
from rag.dual_vector_store import get_store
from security.rbac import UserContext, Role
from app.config import RAG_TOP_K


class RBACRetriever:
    """
    RBAC-aware document retriever.
    Enforces two of the three RBAC gates:

    Gate 1 — Index Selection:
        Public users only query public_index.
        Physical separation — private index never touched.

    Gate 2 — Metadata Access Check:
        Every retrieved document is checked against:
        (a) user.allowed_access_levels
        (b) department scoping rules
    """

    def __init__(self):
        self.store = get_store()

    def retrieve(self, query: str,
                 user: UserContext,
                 top_k: int = RAG_TOP_K) -> List[Document]:
        """
        Retrieve documents the user is allowed to see.
        Returns list of Document objects that passed both gates.
        """
        candidates = []

        # ── GATE 1: Index Selection ──────────────────────────────────
        # Always search public index for all users
        public_results = self.store.search_public(query, top_k)
        candidates.extend(public_results)

        # Only search private index if user has elevated access
        if AccessLevel.INTERNAL in user.allowed_access_levels:
            private_results = self.store.search_private(query, top_k)
            candidates.extend(private_results)

        # Sort all candidates by similarity score descending
        candidates.sort(key=lambda x: x[1], reverse=True)

        # ── GATE 2: Metadata Access Check ───────────────────────────
        allowed_docs = []
        blocked_docs = []

        for doc, score in candidates:
            if self._access_check(doc, user):
                allowed_docs.append(doc)
            else:
                blocked_docs.append(doc)
                print(f"[RBAC] Blocked doc {doc.doc_id!r} "
                      f"(level={doc.access_level.value}, "
                      f"dept={doc.department}) "
                      f"for user role={user.role.value}")

        # Return top_k allowed documents
        result = allowed_docs[:top_k]

        print(f"[RBAC] Retrieved {len(result)} docs "
              f"({len(blocked_docs)} blocked) "
              f"for role={user.role.value}")

        return result

    def _access_check(self, doc: Document,
                      user: UserContext) -> bool:
        """
        Gate 2 access check.
        Returns True only if BOTH conditions are met:
        1. Document access level is in user's allowed levels
        2. Department scoping passes
        """
        # Check 1: Access level
        if doc.access_level not in user.allowed_access_levels:
            return False

        # Check 2: Department scoping
        # 'all' docs visible to everyone with correct access level
        if doc.department == "all":
            return True

        # IT support and admin bypass department filtering
        if user.role in [Role.IT_SUPPORT, Role.IT_ADMIN]:
            return True

        # Employee must match department
        if doc.department == user.department:
            return True

        return False

    def get_audit_log(self, query: str,
                      user: UserContext) -> dict:
        """
        Returns detailed audit log of retrieval decision.
        Used by the API audit endpoint.
        """
        candidates = []

        public_results = self.store.search_public(query, RAG_TOP_K)
        candidates.extend([(d, s, "public")
                           for d, s in public_results])

        if AccessLevel.INTERNAL in user.allowed_access_levels:
            private_results = self.store.search_private(
                query, RAG_TOP_K
            )
            candidates.extend([(d, s, "private")
                               for d, s in private_results])

        audit = {
            "user_role":       user.role.value,
            "user_department": user.department,
            "allowed_levels":  [l.value
                                for l in user.allowed_access_levels],
            "candidates":      [],
            "allowed":         [],
            "blocked":         [],
        }

        for doc, score, index_type in candidates:
            entry = {
                "doc_id":       doc.doc_id,
                "access_level": doc.access_level.value,
                "department":   doc.department,
                "score":        round(score, 4),
                "index":        index_type,
            }
            audit["candidates"].append(entry)
            if self._access_check(doc, user):
                audit["allowed"].append(entry)
            else:
                audit["blocked"].append(entry)

        return audit


# Singleton instance
_retriever = None

def get_retriever() -> RBACRetriever:
    """Return singleton retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = RBACRetriever()
    return _retriever