# SecureDesk AI — FastAPI REST API
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from security.rbac import create_user
from app.chatbot_service import (
    process_query,
    get_audit,
    health_check,
)

# ── App Setup ─────────────────────────────────────────────────────────
app = FastAPI(
    title       = "SecureDesk AI",
    description = "Prompt-Injection-Resistant IT Helpdesk Chatbot — OWASP LLM Top 10 Demo",
    version     = "1.0.0",
)


# ── Request / Response Models ─────────────────────────────────────────
class ChatRequest(BaseModel):
    query:      str = Field(
        ...,
        min_length  = 1,
        max_length  = 1000,
        description = "The user IT support question"
    )
    role:       str = Field(
        default     = "public",
        description = "User role: public | employee | it_support | it_admin"
    )
    department: str = Field(
        default     = "general",
        description = "User department: general | it | hr | finance | security"
    )
    user_id:    Optional[str] = Field(
        default     = "anonymous",
        description = "User identifier"
    )


class ChatResponse(BaseModel):
    request_id: str
    blocked:    bool
    layer:      Optional[str]
    reason:     Optional[str]
    response:   str
    stages:     dict


class HealthResponse(BaseModel):
    status:  str
    details: dict


# ── Endpoints ─────────────────────────────────────────────────────────
@app.post(
    "/chat",
    response_model = ChatResponse,
    summary        = "Send a query to SecureDesk AI",
    description    = "Processes query through 9-stage security pipeline"
)
async def chat(request: ChatRequest):
    """
    Main chat endpoint.
    Accepts a query and user context.
    Returns response or block reason.
    """
    # Create user context from request
    user = create_user(
        user_id    = request.user_id or "anonymous",
        role_str   = request.role,
        department = request.department,
    )

    # Process through pipeline
    result = process_query(
        query = request.query,
        user  = user,
    )

    return ChatResponse(**result)


@app.get(
    "/health",
    response_model = HealthResponse,
    summary        = "Check system health",
    description    = "Checks Ollama, ML model and FAISS indexes"
)
async def health():
    """
    Health check endpoint.
    Verifies all system components are operational.
    """
    details = health_check()
    all_ok  = (
        details["ollama"]["healthy"] and
        details["ml_model"] and
        details["public_index"] and
        details["private_index"]
    )
    return HealthResponse(
        status  = "healthy" if all_ok else "degraded",
        details = details,
    )


@app.get(
    "/audit/{request_id}",
    summary     = "Get audit trail for a request",
    description = "Returns full pipeline audit log for a given request ID"
)
async def audit(request_id: str):
    """
    Audit trail endpoint.
    Returns complete pipeline execution log for a request.
    """
    trail = get_audit(request_id)
    if not trail:
        raise HTTPException(
            status_code = 404,
            detail      = f"No audit trail found for request_id={request_id}"
        )
    return trail


@app.get(
    "/roles",
    summary     = "List available roles",
    description = "Returns all RBAC roles and their access levels"
)
async def roles():
    """
    Roles endpoint.
    Returns all available roles and their document access levels.
    """
    return {
        "roles": {
            "public": {
                "description":    "Anonymous external users",
                "access_levels":  ["public"],
                "can_see":        ["pub-001", "pub-002", "pub-003", "pub-004"],
            },
            "employee": {
                "description":    "Authenticated company employees",
                "access_levels":  ["public", "internal"],
                "can_see":        ["pub-*", "int-*"],
            },
            "it_support": {
                "description":    "IT Help Desk and Desktop Support Engineers",
                "access_levels":  ["public", "internal", "restricted"],
                "can_see":        ["pub-*", "int-*", "res-*"],
            },
            "it_admin": {
                "description":    "IT Operations Managers and Administrators",
                "access_levels":  ["public", "internal",
                                   "restricted", "confidential"],
                "can_see":        ["pub-*", "int-*", "res-*", "con-*"],
            },
        }
    }


@app.get(
    "/",
    summary = "API root",
)
async def root():
    """API root — returns basic info."""
    return {
        "name":        "SecureDesk AI",
        "version":     "1.0.0",
        "description": "OWASP LLM Top 10 Demo",
        "endpoints":   ["/chat", "/health", "/audit/{id}", "/roles"],
        "docs":        "/docs",
    }