"""FastAPI backend exposing the 8-stage ReimburseIQ pipeline and FinOps ledger."""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config.settings import get_settings
from src.assistant_context import build_employee_assistant_context
from src.audit_engine import ExpenseAuditEngine, ReceiptExtractionError, get_sample_receipts
from src.auth import AuthSession, create_access_token, verify_access_token
from src.pipeline import ReimburseIQPipeline
from src.te_assistant import ConversationalTEAssistant, TEChatRequest, TEChatResponse, TEContext
from src.schemas import (
    AdminPolicyConfig,
    AuditClaimRecord,
    AuditSubmitRequest,
    HumanReviewAction,
    QueryRequest,
    QueryResponse,
    SlotState,
)


@lru_cache(maxsize=1)
def get_pipeline() -> ReimburseIQPipeline:
    """Singleton pipeline instance reused across FastAPI requests."""
    return ReimburseIQPipeline()


@lru_cache(maxsize=1)
def get_audit_engine() -> ExpenseAuditEngine:
    """Singleton deterministic receipt audit engine sharing the same SQLite DB & LLM client."""
    pipe = get_pipeline()
    return ExpenseAuditEngine(db=pipe.db, llm_client=pipe.llm)


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipe = get_pipeline()
    get_audit_engine()
    # Warm up local embedding model once at startup so Turn 1/2 stay sub-50ms
    pipe.embedder.encode_one("warmup")
    yield


settings = get_settings()
app = FastAPI(
    title="ReimburseIQ API",
    description=(
        "Cost-governed, 5-tier RAG-based AI HR assistant for employee reimbursements "
        "(CODERED'26 — GALENT / PS 01 — Team SUPACODERS)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service readiness, active free-tier LLM providers, and thresholds."""
    pipe = get_pipeline()
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "configured_llm_providers": pipe.llm.configured_providers(),
        "policy_chunks": len(pipe.retriever.chunks),
        "tier_router": {
            "loaded": pipe.router is not None,
            "metadata": pipe.router.metadata if pipe.router is not None else {},
        },
        "thresholds": {
            "cache_similarity": settings.CACHE_SIMILARITY_THRESHOLD,
            "rerank_ambiguity_margin": settings.RERANK_AMBIGUITY_MARGIN,
            "tier2_confidence": settings.TIER2_CONFIDENCE_THRESHOLD,
            "tier3_confidence": settings.TIER3_CONFIDENCE_THRESHOLD,
        },
    }


@app.post("/query", response_model=QueryResponse)
def query_reimburseiq(request: QueryRequest) -> QueryResponse:
    """Execute the 8-stage ReimburseIQ pipeline (or Naive Baseline when toggle is off)."""
    return get_pipeline().run(request)


@app.get("/slots/{conversation_id}", response_model=SlotState)
def get_slots(conversation_id: str) -> SlotState:
    """Inspect active slot memory for a conversation."""
    return get_pipeline().slots.get_slots(conversation_id)


@app.delete("/slots/{conversation_id}")
def reset_conversation(conversation_id: str) -> dict[str, str]:
    """Clear slot memory and history for a conversation."""
    get_pipeline().slots.clear_conversation(conversation_id)
    return {"status": "cleared", "conversation_id": conversation_id}


@app.get("/ledger")
def get_ledger() -> dict[str, Any]:
    """Return cumulative FinOps telemetry and recent per-query cost records."""
    return get_pipeline().ledger.get_summary()


@app.post("/ingest")
def ingest_policy() -> dict[str, Any]:
    """Re-ingest policy markdown into ChromaDB and BM25."""
    count = get_pipeline().retriever.ingest(force=True)
    return {"status": "ingested", "chunks": count}


@app.post("/cache/clear")
def clear_cache() -> dict[str, str]:
    """Clear the SQLite semantic cache."""
    get_pipeline().cache.clear()
    return {"status": "cache_cleared"}


# ==============================================================================
# Enterprise Deterministic Receipt Audit, Policy Configurator & ROI Endpoints
# ==============================================================================


@app.get("/audit/samples")
def audit_samples() -> list[dict[str, str]]:
    """Return pre-loaded Indian corporate receipt edge-case scenarios."""
    return get_sample_receipts()


@app.post("/audit/inspect", response_model=AuditClaimRecord)
def audit_inspect(req: AuditSubmitRequest) -> AuditClaimRecord:
    """Preview the ML Audit Model inspection without persisting to SQLite yet."""
    return get_audit_engine().inspect_receipt(req)


@app.post("/audit/submit", response_model=AuditClaimRecord)
def audit_submit(req: AuditSubmitRequest) -> AuditClaimRecord:
    """Execute the 4-step deterministic receipt audit pipeline and store the claim."""
    return get_audit_engine().submit_claim(req)


@app.post("/audit/submit-image", response_model=AuditClaimRecord)
async def audit_submit_image(
    file: UploadFile = File(...),
    employee_id: str = Form("EMP-1042"),
    employee_grade: str = Form("L3"),
    city_tier: str = Form("METRO"),
    trip_days: int = Form(3),
    trip_id: str | None = Form("TRIP-BLR-2026"),
    trip_name: str | None = Form("Bengaluru Client Visit - 3 Days"),
) -> AuditClaimRecord:
    """Preprocess receipt image/PDF via Pillow and run multimodal + deterministic audit."""
    raw_bytes = await file.read()
    fname = file.filename or "receipt.jpg"
    req = AuditSubmitRequest(
        receipt_text=f"[Uploaded Receipt: {fname}]",
        employee_id=employee_id,
        employee_grade=employee_grade,
        city_tier="NON_METRO" if city_tier == "NON_METRO" else "METRO",
        trip_days=trip_days,
        trip_id=trip_id,
        trip_name=trip_name,
    )
    img_bytes = raw_bytes if fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) else None
    try:
        return get_audit_engine().submit_claim(req, image_bytes=img_bytes, filename=fname)
    except ReceiptExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/audit/claims", response_model=list[AuditClaimRecord])
def audit_list_claims(
    trip_id: str | None = None,
    only_human_review: bool = False,
) -> list[AuditClaimRecord]:
    """List audited claims, optionally filtered by Trip Bundle or Human Review queue."""
    return get_audit_engine().list_claims(trip_id=trip_id, only_human_review=only_human_review)


@app.get("/audit/trips")
def audit_list_trips() -> list[dict[str, Any]]:
    """Return grouped Business Trip Bundles with consolidated budget & payout totals."""
    return get_audit_engine().list_trips()


@app.post("/audit/claims/{claim_id}/review", response_model=AuditClaimRecord)
def audit_review_claim(claim_id: str, action: HumanReviewAction) -> AuditClaimRecord:
    """Apply a Human-in-the-Loop review decision to a flagged claim."""
    updated = get_audit_engine().review_claim(claim_id, action)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found")
    return updated


@app.get("/audit/policy", response_model=AdminPolicyConfig)
def audit_get_policy() -> AdminPolicyConfig:
    """Fetch active Admin Policy Configurator parameters."""
    return get_audit_engine().get_policy_config()


@app.put("/audit/policy", response_model=AdminPolicyConfig)
def audit_update_policy(cfg: AdminPolicyConfig) -> AdminPolicyConfig:
    """Update live Admin Policy Configurator parameters."""
    return get_audit_engine().save_policy_config(cfg)


@app.post("/audit/rerun")
def audit_rerun() -> dict[str, Any]:
    """Re-run policy evaluation across stored claims using updated Admin Policy rules."""
    return get_audit_engine().rerun_all_claims()


@app.get("/audit/roi")
def audit_roi() -> dict[str, Any]:
    """Return Hero AI Cost-Savings Receipt metrics."""
    return get_audit_engine().get_roi_summary()


@app.post("/te/chat", response_model=TEChatResponse)
def te_chat(req: TEChatRequest) -> TEChatResponse:
    """Conversational Corporate Travel & Expense (T&E) Assistant endpoint."""
    return ConversationalTEAssistant(llm_client=get_pipeline().llm).reply(req)


class HREmployeeUpdate(BaseModel):
    employee_label: str
    employee_level: str
    edited_by: str = "HR-ADMIN-01"


def _require_hr_role(x_user_role: str | None) -> str:
    if (x_user_role or "").strip().upper() != "HR_ADMIN":
        raise HTTPException(status_code=403, detail="HR_ADMIN role required.")
    return "HR_ADMIN"


@app.get("/hr/employees")
def hr_list_employees(x_user_role: str | None = Header(default=None)) -> dict[str, Any]:
    role = _require_hr_role(x_user_role)
    return {"employees": get_audit_engine().list_employee_profiles(role)}


@app.patch("/hr/employees/{employee_id}")
def hr_update_employee(
    employee_id: str,
    body: HREmployeeUpdate,
    x_user_role: str | None = Header(default=None),
) -> dict[str, Any]:
    role = _require_hr_role(x_user_role)
    try:
        updated = get_audit_engine().update_employee_profile(
            employee_id=employee_id,
            employee_label=body.employee_label,
            employee_level=body.employee_level,
            edited_by=body.edited_by,
            caller_role=role,
        )
        return {"employee": updated}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/hr/employee-edits")
def hr_list_employee_edits(x_user_role: str | None = Header(default=None)) -> dict[str, Any]:
    role = _require_hr_role(x_user_role)
    return {"edits": get_audit_engine().list_employee_edit_logs(role)}


@app.get("/employee/profile/{employee_id}")
def get_employee_profile_endpoint(employee_id: str) -> dict[str, Any]:
    prof = get_audit_engine().get_employee_profile(employee_id.strip().upper())
    if not prof:
        raise HTTPException(status_code=404, detail=f"Employee {employee_id} not found")
    return {"profile": prof}


# ==============================================================================
# Signed-Token Auth & Scoped Employee Profile / Claims / Grounded Assistant
# ==============================================================================


class AuthLoginRequest(BaseModel):
    user_id: str
    pin: str
    role: str = "EMPLOYEE"


class EmployeeProfileSelfUpdate(BaseModel):
    employee_level: str | None = None
    base_city: str | None = None
    department: str | None = None


class EmployeeAssistantQuery(BaseModel):
    query: str
    context: TEContext | None = None


def _require_auth_session(authorization: str | None = Header(default=None)) -> AuthSession:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Bearer token.")
    token = authorization.split(" ", 1)[1].strip()
    session = verify_access_token(token)
    if session is None:
        raise HTTPException(status_code=401, detail="Invalid or expired session token.")
    return session


@app.post("/auth/login")
def auth_login(body: AuthLoginRequest) -> dict[str, Any]:
    uid = body.user_id.strip().upper()
    role_req = body.role.strip().upper()
    if not uid or not body.pin.strip():
        raise HTTPException(status_code=400, detail="User ID and PIN are required.")

    if role_req == "HR_ADMIN":
        if uid != "HR-ADMIN-01" or body.pin.strip() != "admin123":
            raise HTTPException(status_code=401, detail="Invalid HR Admin credentials.")
        token = create_access_token(uid, "HR_ADMIN")
        return {"access_token": token, "token_type": "bearer", "user_id": uid, "role": "HR_ADMIN", "profile": None}

    prof = get_audit_engine().get_employee_profile(uid)
    if not prof:
        raise HTTPException(status_code=401, detail="Unknown employee ID.")
    token = create_access_token(uid, "EMPLOYEE")
    return {"access_token": token, "token_type": "bearer", "user_id": uid, "role": "EMPLOYEE", "profile": prof}


@app.get("/employee/me")
def employee_get_me(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    session = _require_auth_session(authorization)
    prof = get_audit_engine().get_employee_profile(session.user_id)
    if not prof:
        raise HTTPException(status_code=404, detail="Authenticated employee profile not found.")
    return {"profile": prof}


@app.patch("/employee/me")
def employee_update_me(
    body: EmployeeProfileSelfUpdate,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    session = _require_auth_session(authorization)
    if session.role != "EMPLOYEE":
        raise HTTPException(status_code=403, detail="Only employees can update their own employee profile.")
    try:
        updated = get_audit_engine().update_own_profile(
            employee_id=session.user_id,
            employee_level=body.employee_level,
            base_city=body.base_city,
            department=body.department,
        )
        return {"profile": updated}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/employee/claims", response_model=list[AuditClaimRecord])
def employee_list_own_claims(authorization: str | None = Header(default=None)) -> list[AuditClaimRecord]:
    session = _require_auth_session(authorization)
    return get_audit_engine().list_claims(employee_id=session.user_id)


@app.post("/employee/assistant", response_model=TEChatResponse)
def employee_grounded_assistant(
    body: EmployeeAssistantQuery,
    authorization: str | None = Header(default=None),
) -> TEChatResponse:
    session = _require_auth_session(authorization)
    engine = get_audit_engine()
    grounded = build_employee_assistant_context(engine, session.user_id, body.query)
    return ConversationalTEAssistant(llm_client=get_pipeline().llm).reply_grounded(
        body.query,
        grounded,
        base_ctx=body.context,
    )
