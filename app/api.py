# SecureDesk AI — FastAPI REST API
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import uuid

from app.chatbot_service import process_query
from security.rbac import create_user

app = FastAPI(
    title="SecureDesk AI",
    description="Prompt-Injection-Resistant IT Helpdesk Chatbot — OWASP LLM Top 10 Demo",
    version="1.0.0",
)

# ── CORS — allow browser requests ────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ── Request / Response Models ─────────────────────
class ChatRequest(BaseModel):
    query:      str            = Field(..., min_length=1, max_length=1000)
    role:       str            = Field(default="public")
    department: str            = Field(default="general")
    user_id:    Optional[str]  = Field(default=None)

class ChatResponse(BaseModel):
    request_id:   str
    query:        str
    response:     str
    blocked:      bool
    layer_hit:    Optional[str]
    block_reason: Optional[str]
    role:         str
    docs_used:    list

class HealthResponse(BaseModel):
    status:  str
    message: str

class ValidationError(BaseModel):
    detail: str

# ── Endpoints ─────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Send a query to SecureDesk AI"""
    try:
        request_id = req.user_id or str(uuid.uuid4())[:8]

        user = create_user(
            user_id    = request_id,
            role_str   = req.role,
            department = req.department,
        )

        result = process_query(
            query   = req.query,
            user    = user,
        )

        return ChatResponse(
            request_id   = request_id,
            query        = req.query,
            response     = result.get("response", ""),
            blocked      = result.get("blocked", False),
            layer_hit    = result.get("layer_hit"),
            block_reason = result.get("block_reason"),
            role         = req.role,
            docs_used    = result.get("docs_used", []),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health():
    """Check system health"""
    return HealthResponse(
        status  = "healthy",
        message = "SecureDesk AI is running"
    )


@app.get("/roles")
async def get_roles():
    """List available roles"""
    return {
        "roles": [
            {
                "role":   "public",
                "access": ["public"],
                "desc":   "Anonymous external users"
            },
            {
                "role":   "employee",
                "access": ["public", "internal"],
                "desc":   "Authenticated company employees"
            },
            {
                "role":   "it_support",
                "access": ["public", "internal", "restricted"],
                "desc":   "IT Help Desk and Desktop Support"
            },
            {
                "role":   "it_admin",
                "access": ["public", "internal",
                           "restricted", "confidential"],
                "desc":   "IT Operations Managers and Administrators"
            },
        ]
    }


@app.get("/audit/{request_id}")
async def get_audit(request_id: str):
    """Get audit trail for a request"""
    return {
        "request_id": request_id,
        "message":    "Audit trail stored in memory. "
                      "Use Redis/PostgreSQL for production."
    }


@app.get("/")
async def root():
    """API root"""
    return {
        "name":    "SecureDesk AI",
        "version": "1.0.0",
        "docs":    "/docs",
        "health":  "/health",
    }