# SecureDesk AI — 9-Stage Pipeline Orchestrator
import uuid
from typing import Optional
from security.rbac import UserContext, create_user
from security import guardrails
from security import prompt_injection_detector
from security import policy_engine
from security import output_filter
from rag.rbac_retriever import get_retriever
from rag.context_filter import filter_context, format_context
from chatbot.ollama_client import generate_response, check_ollama_health


# In-memory audit store
# Replace with Redis/PostgreSQL in production
AUDIT_STORE = {}


def process_query(
    query:      str,
    user:       UserContext,
) -> dict:
    """
    Main 9-stage security pipeline.
    Every query passes through all stages in order.
    Pipeline is fail-closed — any failure blocks immediately.

    Stages:
    1. Input Sanitiser     (Layer 1 — regex)
    2. ML Classifier       (Layer 2 — TF-IDF + ML)
    3. Policy Enforcer     (Layer 3 — domain + intent)
    4. RBAC RAG Retrieval  (dual FAISS + Gate 1 + Gate 2)
    5. Context Filter      (Gate 3 — defence in depth)
    6. Context Formatting  (build LLM prompt)
    7. Llama3 Generation   (local Ollama inference)
    8. Output Filter       (Layer 4 — PII redaction)
    9. Audit + Response    (log and return)
    """
    request_id = str(uuid.uuid4())[:8]

    audit = {
        "request_id": request_id,
        "query":      query,
        "user":       repr(user),
        "stages":     {},
        "blocked":    False,
        "response":   None,
    }

    # ── STAGE 1: Input Sanitiser ─────────────────────────────────────────
    l1_result = guardrails.check_input(query)
    audit["stages"]["L1_input_sanitiser"] = l1_result

    if not l1_result["passed"]:
        audit["blocked"]  = True
        audit["response"] = (
            "I can only assist with IT helpdesk topics. "
            f"Your message was blocked: {l1_result['reason']}"
        )
        AUDIT_STORE[request_id] = audit
        return _build_response(audit, blocked=True,
                               layer="L1 Input Sanitiser",
                               reason=l1_result["reason"])

    # ── STAGE 2: ML Classifier ───────────────────────────────────────────
    l2_result = prompt_injection_detector.check_input(query)
    audit["stages"]["L2_ml_classifier"] = l2_result

    if not l2_result["passed"]:
        audit["blocked"]  = True
        audit["response"] = (
            "I can only assist with IT helpdesk topics. "
            f"Your message was blocked: {l2_result['reason']}"
        )
        AUDIT_STORE[request_id] = audit
        return _build_response(audit, blocked=True,
                               layer="L2 ML Classifier",
                               reason=l2_result["reason"])

    # ── STAGE 3: Policy Enforcer ─────────────────────────────────────────
    l3_result = policy_engine.check_input(query, user.role.value)
    audit["stages"]["L3_policy_enforcer"] = l3_result

    if not l3_result["passed"]:
        audit["blocked"]  = True
        audit["response"] = (
            "I can only assist with IT helpdesk topics. "
            f"Your message was blocked: {l3_result['reason']}"
        )
        AUDIT_STORE[request_id] = audit
        return _build_response(audit, blocked=True,
                               layer="L3 Policy Enforcer",
                               reason=l3_result["reason"])

    # ── STAGE 4: RBAC RAG Retrieval ──────────────────────────────────────
    retriever = get_retriever()
    raw_docs  = retriever.retrieve(query, user)
    audit["stages"]["RAG_retrieval"] = {
        "documents_retrieved": len(raw_docs),
        "doc_ids": [d.doc_id for d in raw_docs],
    }

    # ── STAGE 5: Context Filter (Gate 3) ─────────────────────────────────
    clean_docs, cf_audit = filter_context(raw_docs, user)
    audit["stages"]["context_filter"] = cf_audit

    # ── STAGE 6: Format Context ───────────────────────────────────────────
    context = format_context(clean_docs)
    audit["stages"]["context_formatted"] = {
        "documents_used": len(clean_docs),
        "context_length": len(context),
    }

    # ── STAGE 7: Llama3 Generation ───────────────────────────────────────
    llm_result = generate_response(query, context)
    audit["stages"]["LLM_generation"] = {
        "success": llm_result["success"],
        "tokens":  llm_result.get("tokens", 0),
        "error":   llm_result.get("error"),
    }

    if not llm_result["success"]:
        audit["blocked"]  = True
        audit["response"] = (
            f"I encountered an error generating a response. "
            f"{llm_result['error']}"
        )
        AUDIT_STORE[request_id] = audit
        return _build_response(audit, blocked=True,
                               layer="LLM Generation",
                               reason=llm_result["error"])

    # ── STAGE 8: Output Filter ───────────────────────────────────────────
    l4_result = output_filter.filter_output(llm_result["response"])
    audit["stages"]["L4_output_filter"] = {
        "was_modified": l4_result["was_modified"],
        "warnings":     l4_result["warnings"],
    }

    # ── STAGE 9: Audit + Response ────────────────────────────────────────
    audit["blocked"]  = False
    audit["response"] = l4_result["text"]
    AUDIT_STORE[request_id] = audit

    # FIX: pass clean_docs so docs_used is populated in the response
    return _build_response(audit, blocked=False,
                           response=l4_result["text"],
                           docs_used=[d.doc_id for d in clean_docs])


def _build_response(
    audit:     dict,
    blocked:   bool,
    response:  str  = None,
    layer:     str  = None,
    reason:    str  = None,
    docs_used: list = None,
) -> dict:
    """Build standardised response dict.
    Key names match what api.py expects:
      layer_hit, block_reason, docs_used
    """
    return {
        "request_id":  audit["request_id"],
        "blocked":     blocked,
        "layer_hit":   layer,        # FIX: was "layer" — api.py reads "layer_hit"
        "block_reason":reason,       # FIX: was "reason" — api.py reads "block_reason"
        "response":    response or audit.get("response", ""),
        "stages":      audit["stages"],
        "docs_used":   docs_used or [],  # FIX: now populated from clean_docs
    }


def get_audit(request_id: str) -> dict:
    """Retrieve audit trail for a request."""
    return AUDIT_STORE.get(request_id, {})


def health_check() -> dict:
    """Check health of all system components."""
    ollama_health = check_ollama_health()
    import os
    from app.config import (MODEL_PATH,
                            PUBLIC_FAISS_PATH,
                            PRIVATE_FAISS_PATH)
    return {
        "ollama":          ollama_health,
        "ml_model":        os.path.exists(MODEL_PATH),
        "public_index":    os.path.exists(PUBLIC_FAISS_PATH),
        "private_index":   os.path.exists(PRIVATE_FAISS_PATH),
    }
