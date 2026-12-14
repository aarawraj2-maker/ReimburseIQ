"""ReimburseIQ — Enterprise Travel & Expense Management Platform.

Presentation layer styled with a warm off-white canvas (`#F7F6F2`), white
surfaces (`#FFFFFF`), deep forest-green accents (`#14532D`), muted gray text
(`#6B7280`), thin borders (`#E5E4DE`), and restrained status badges.
"""

from __future__ import annotations

import io
import os
import sys
import uuid
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import requests
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import get_settings
from src.audit_engine import (
    ExpenseAuditEngine,
    ReceiptExtractionError,
    get_sample_receipts,
    map_city_to_tier,
    preprocess_receipt_image,
)
from src.auth import create_access_token, verify_access_token
from src.assistant_context import build_employee_assistant_context
from src.pipeline import ReimburseIQPipeline
from src.schemas import AdminPolicyConfig, AuditSubmitRequest, HumanReviewAction, QueryRequest
from src.te_assistant import ConversationalTEAssistant, TEChatRequest, TEContext

settings = get_settings()
API_URL = os.getenv("API_BASE_URL", settings.API_BASE_URL).rstrip("/")

st.set_page_config(
    page_title="ReimburseIQ — Enterprise Expense Management",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Enterprise Fintech Design System (Reference-Inspired) -------------------
st.markdown(
    """
    <style>
    html, body, .stApp {
        background-color: #F9F8F5;
        color: #111827;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        font-size: 16px;
        line-height: 1.5;
    }
    .stMarkdown, .stMarkdown p, .stMarkdown li, [data-testid="stChatMessageContent"] {
        font-size: 1rem !important;
        line-height: 1.55 !important;
        color: #111827;
    }
    .stMarkdown table {
        width: 100%;
        border-collapse: collapse;
        margin: 10px 0;
        font-size: 0.92rem;
    }
    .stMarkdown th, .stMarkdown td {
        padding: 8px 10px;
        border-bottom: 1px solid #E5E7EB;
        text-align: left;
    }
    .stMarkdown th {
        font-weight: 700;
        color: #1F2937;
        background: #F3F4F6;
    }
    h1 { font-size: 1.75rem !important; line-height: 1.25 !important; }
    h2 { font-size: 1.38rem !important; line-height: 1.3 !important; }
    h3 { font-size: 1.18rem !important; line-height: 1.35 !important; }
    h4 { font-size: 1.05rem !important; line-height: 1.4 !important; }
    /* Deep Forest-Green Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #12261E;
        border-right: 1px solid #1C382D;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
        color: #E5E7EB !important;
    }
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #9CA3AF !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #1F3B2F !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background-color: #1B352A !important;
        color: #F3F4F6 !important;
        border: 1px solid #2A4D3E !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #244638 !important;
        border-color: #86EFAC !important;
    }
    section[data-testid="stSidebar"] .stRadio > div {
        gap: 4px;
    }
    section[data-testid="stSidebar"] .stRadio label {
        background: transparent;
        border-radius: 8px;
        padding: 6px 10px;
        margin: 0;
        font-size: 0.88rem;
        font-weight: 500;
        color: #D1D5DB !important;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: #1B352A;
        color: #FFFFFF !important;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 4px 2px 12px 2px;
    }
    .brand-mark {
        width: 32px;
        height: 32px;
        border-radius: 8px;
        background: #A7F3D0;
        color: #12261E;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.05rem;
    }
    .sidebar-ws-card {
        background: #1B352A;
        border: 1px solid #284B3C;
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 12px;
    }
    .sidebar-savings-card {
        background: #1B352A;
        border: 1px solid #284B3C;
        border-radius: 10px;
        padding: 12px;
        margin: 10px 0;
    }
    section[data-testid="stSidebar"] .badge-approved {
        color: #166534 !important;
    }
    section[data-testid="stSidebar"] .badge-admin {
        color: #1E3A8A !important;
    }
    .block-container {
        padding-top: 2.75rem;
        padding-bottom: 1.5rem;
        max-width: 96%;
    }
    h1, h2, h3, h4 {
        color: #111827;
        letter-spacing: -0.015em;
    }
    p, label, span, div[data-testid="stMarkdownContainer"] {
        color: #111827;
    }
    .stCaption, [data-testid="stCaptionContainer"] {
        color: #6B7280 !important;
    }
    /* Form controls */
    .stTextInput input, .stTextArea textarea, .stNumberInput input,
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        border: 1px solid #E2E0D8 !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus, .stNumberInput input:focus {
        border-color: #1B5E3F !important;
        box-shadow: 0 0 0 2px rgba(27, 94, 63, 0.14) !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #FAFAF8 !important;
        border: 1px dashed #D6D5CE !important;
        border-radius: 8px !important;
        color: #111827 !important;
    }
    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        background-color: #FFFFFF;
        color: #111827;
        border: 1px solid #E2E0D8;
        border-radius: 8px;
        font-weight: 500;
        font-size: 0.86rem;
        padding: 0.42rem 0.85rem;
        box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #F3F1EC;
        border-color: #1B5E3F;
        color: #1B5E3F;
    }
    .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
        outline: 2px solid #1B5E3F !important;
        outline-offset: 2px;
    }
    .stButton > button[kind="primary"],
    .stButton > button[kind="primary"] *,
    button[data-testid="stBaseButton-primary"],
    button[data-testid="stBaseButton-primary"] * {
        background-color: #1B5E3F !important;
        color: #FFFFFF !important;
        border-color: #1B5E3F !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button[kind="primary"]:hover *,
    button[data-testid="stBaseButton-primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover * {
        background-color: #14472F !important;
        border-color: #14472F !important;
        color: #FFFFFF !important;
    }
    /* Tabs */
    button[data-baseweb="tab"] {
        color: #6B7280 !important;
        font-weight: 500;
        font-size: 0.88rem;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #1B5E3F !important;
        font-weight: 600;
    }
    /* Metrics */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #EAE8E1;
        border-radius: 10px;
        padding: 8px 10px;
        box-shadow: 0 1px 2px rgba(17, 24, 39, 0.02);
    }
    [data-testid="stMetricLabel"] {
        color: #6B7280 !important;
        font-size: 0.72rem !important;
    }
    [data-testid="stMetricValue"] {
        color: #111827 !important;
        font-size: 1.05rem !important;
        font-family: 'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, monospace;
        font-variant-numeric: tabular-nums;
    }
    .bundle-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.77rem;
        margin-top: 8px;
    }
    .bundle-table th {
        text-align: left;
        padding: 6px 8px;
        border-bottom: 1px solid #E5E4DE;
        color: #6B7280;
        font-weight: 700;
        white-space: nowrap;
    }
    .bundle-table td {
        padding: 7px 8px;
        border-bottom: 1px solid #F1EFEA;
        color: #111827;
        vertical-align: middle;
    }
    .nowrap { white-space: nowrap; }
    /* Enterprise Shell Components */
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #FFFFFF;
        border: 1px solid #EAE8E1;
        border-radius: 10px;
        padding: 9px 16px;
        margin-bottom: 14px;
        box-shadow: 0 1px 2px rgba(17, 24, 39, 0.02);
    }
    .breadcrumbs {
        font-size: 0.82rem;
        color: #6B7280;
    }
    .breadcrumbs strong {
        color: #111827;
        font-weight: 600;
    }
    .avatar-circle {
        width: 28px;
        height: 28px;
        border-radius: 999px;
        background: #E8F3EC;
        color: #1B5E3F;
        font-size: 0.72rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }
    .fintech-card {
        background: #FFFFFF;
        border: 1px solid #EAE8E1;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: 0 1px 2px rgba(17, 24, 39, 0.02);
    }
    .login-card {
        background: #FFFFFF;
        border: 1px solid #EAE8E1;
        border-top: 3px solid #1B5E3F;
        border-radius: 10px;
        padding: 20px 24px;
        margin-top: 8px;
        box-shadow: 0 2px 6px rgba(17, 24, 39, 0.04);
    }
    .mono-num {
        font-family: 'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, monospace;
        font-variant-numeric: tabular-nums;
    }
    .badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        white-space: nowrap;
    }
    .badge-approved { background: #ECFDF3; color: #166534; border: 1px solid #BBF7D0; }
    .badge-partial  { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
    .badge-flagged  { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
    .badge-rejected { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .badge-admin    { background: #EFF6FF; color: #1E3A8A; border: 1px solid #BFDBFE; }
    .rule-pill {
        display: inline-block;
        background: #F3F1EC;
        color: #1F2937;
        border: 1px solid #E2E0D8;
        border-radius: 5px;
        padding: 2px 7px;
        margin-right: 6px;
        font-size: 0.73rem;
        font-family: 'JetBrains Mono', monospace;
    }
    .receipt-hero {
        background: #FFFFFF;
        border: 1px solid #EAE8E1;
        border-top: 3px solid #1B5E3F;
        border-radius: 10px 10px 0 0;
        padding: 18px 22px 14px 22px;
    }
    .receipt-perforated {
        background: radial-gradient(circle at 10px 0, transparent 5px, #FFFFFF 5.5px) repeat-x;
        background-size: 20px 10px;
        height: 10px;
        border-bottom: 1px dashed #D6D5CE;
        margin-bottom: 14px;
    }
    .stepper-box {
        display: flex;
        gap: 8px;
        margin: 8px 0 12px 0;
    }
    .step-item {
        flex: 1;
        background: #FAFAF8;
        color: #6B7280;
        border: 1px solid #EAE8E1;
        border-radius: 6px;
        padding: 7px 10px;
        font-size: 0.78rem;
    }
    .step-done {
        border-color: #BBF7D0;
        background: #ECFDF3;
        color: #166534;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Local Fallback Singletons & API Helpers ----------------------------------
@st.cache_resource
def _get_local_pipeline() -> ReimburseIQPipeline:
    return ReimburseIQPipeline()


@st.cache_resource
def _get_local_audit_engine() -> ExpenseAuditEngine:
    pipe = _get_local_pipeline()
    return ExpenseAuditEngine(db=pipe.db, llm_client=pipe.llm)


def _api_get(path: str, params: dict | None = None):
    resp = requests.get(f"{API_URL}{path}", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def _api_post(path: str, payload: dict | None = None):
    resp = requests.post(f"{API_URL}{path}", json=payload or {}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _api_put(path: str, payload: dict):
    resp = requests.put(f"{API_URL}{path}", json=payload, timeout=15)
    resp.raise_for_status()
    return resp.json()


def fetch_samples() -> list[dict]:
    try:
        return _api_get("/audit/samples")
    except Exception:
        return get_sample_receipts()


def fetch_claims(only_review: bool = False) -> list[dict]:
    try:
        data = _api_get("/audit/claims", params={"only_human_review": str(only_review).lower()})
    except Exception:
        data = [c.model_dump() for c in _get_local_audit_engine().list_claims(only_human_review=only_review)]
    if not only_review:
        st.session_state.claims = data
    return data


def fetch_trips() -> list[dict]:
    try:
        return _api_get("/audit/trips")
    except Exception:
        return _get_local_audit_engine().list_trips()


def fetch_roi() -> dict:
    try:
        return _api_get("/audit/roi")
    except Exception:
        return _get_local_audit_engine().get_roi_summary()


def fetch_policy() -> dict:
    try:
        return _api_get("/audit/policy")
    except Exception:
        return _get_local_audit_engine().get_policy_config().model_dump()


def inspect_audit(payload: dict) -> dict:
    try:
        return _api_post("/audit/inspect", payload)
    except Exception:
        return _get_local_audit_engine().inspect_receipt(AuditSubmitRequest(**payload)).model_dump()


def submit_audit(payload: dict) -> dict:
    try:
        return _api_post("/audit/submit", payload)
    except Exception:
        return _get_local_audit_engine().submit_claim(AuditSubmitRequest(**payload)).model_dump()


def submit_image_audit(
    file_bytes: bytes,
    filename: str,
    employee_id: str,
    employee_grade: str,
    city_tier: str,
    trip_days: int,
    trip_id: str | None,
    trip_name: str | None,
) -> dict:
    try:
        resp = requests.post(
            f"{API_URL}/audit/submit-image",
            files={"file": (filename, file_bytes)},
            data={
                "employee_id": employee_id,
                "employee_grade": employee_grade,
                "city_tier": city_tier,
                "trip_days": str(trip_days),
                "trip_id": trip_id or "TRIP-BLR-2026",
                "trip_name": trip_name or "Bengaluru Client Visit - 3 Days",
            },
            timeout=45,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception:
        req = AuditSubmitRequest(
            receipt_text=f"[Uploaded Receipt: {filename}]",
            employee_id=employee_id,
            employee_grade=employee_grade,
            city_tier="NON_METRO" if city_tier == "NON_METRO" else "METRO",
            trip_days=trip_days,
            trip_id=trip_id,
            trip_name=trip_name,
        )
        img_b = file_bytes if filename.lower().endswith((".png", ".jpg", ".jpeg")) else None
        return _get_local_audit_engine().submit_claim(req, image_bytes=img_b, filename=filename).model_dump()


def review_claim_api(claim_id: str, action_payload: dict) -> dict:
    try:
        return _api_post(f"/audit/claims/{claim_id}/review", action_payload)
    except Exception:
        res = _get_local_audit_engine().review_claim(claim_id, HumanReviewAction(**action_payload))
        return res.model_dump() if res else {}


def save_and_rerun_policy(cfg_dict: dict) -> dict:
    try:
        _api_put("/audit/policy", cfg_dict)
        return _api_post("/audit/rerun")
    except Exception:
        eng = _get_local_audit_engine()
        eng.save_policy_config(AdminPolicyConfig(**cfg_dict))
        return eng.rerun_all_claims()


def query_assistant(payload: dict) -> dict:
    try:
        return _api_post("/query", payload)
    except Exception:
        return _get_local_pipeline().run(QueryRequest(**payload)).model_dump()


def te_chat_assistant(query: str, ctx: dict) -> dict:
    payload = {"query": query, "context": ctx}
    try:
        return _api_post("/te/chat", payload)
    except Exception:
        return ConversationalTEAssistant().reply(TEChatRequest(**payload)).model_dump()


def fetch_hr_employees(caller_role: str) -> list[dict]:
    try:
        resp = requests.get(f"{API_BASE_URL}/hr/employees", headers={"X-User-Role": caller_role}, timeout=5)
        resp.raise_for_status()
        return resp.json().get("employees", [])
    except Exception:
        return _get_local_audit_engine().list_employee_profiles(caller_role)


def update_hr_employee(employee_id: str, label: str, level: str, edited_by: str, caller_role: str) -> dict:
    try:
        resp = requests.patch(
            f"{API_BASE_URL}/hr/employees/{employee_id}",
            json={"employee_label": label, "employee_level": level, "edited_by": edited_by},
            headers={"X-User-Role": caller_role},
            timeout=5,
        )
        resp.raise_for_status()
        return resp.json().get("employee", {})
    except Exception:
        return _get_local_audit_engine().update_employee_profile(employee_id, label, level, edited_by, caller_role)


def fetch_hr_employee_edits(caller_role: str) -> list[dict]:
    try:
        resp = requests.get(f"{API_BASE_URL}/hr/employee-edits", headers={"X-User-Role": caller_role}, timeout=5)
        resp.raise_for_status()
        return resp.json().get("edits", [])
    except Exception:
        return _get_local_audit_engine().list_employee_edit_logs(caller_role)


def fetch_employee_profile(employee_id: str) -> dict | None:
    try:
        resp = requests.get(f"{API_BASE_URL}/employee/profile/{employee_id}", timeout=5)
        if resp.status_code == 200:
            return resp.json().get("profile")
    except Exception:
        pass
    return _get_local_audit_engine().get_employee_profile(employee_id)


def update_own_profile_api(token: str, payload: dict) -> tuple[dict | None, str | None]:
    try:
        resp = requests.patch(
            f"{API_BASE_URL}/employee/me",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
            timeout=5,
        )
        if resp.status_code == 200:
            return resp.json().get("profile"), None
        detail = resp.json().get("detail", f"HTTP {resp.status_code}")
        return None, str(detail)
    except Exception:
        sess = verify_access_token(token)
        if not sess:
            return None, "Invalid or expired session token."
        try:
            prof = _get_local_audit_engine().update_own_profile(
                employee_id=sess.user_id,
                employee_level=payload.get("employee_level"),
                base_city=payload.get("base_city"),
                department=payload.get("department"),
            )
            return prof, None
        except Exception as exc:
            return None, str(exc)


def grounded_te_assistant(token: str, query: str, ctx: dict) -> tuple[dict | None, str | None]:
    try:
        resp = requests.post(
            f"{API_BASE_URL}/employee/assistant",
            json={"query": query, "context": ctx},
            headers={"Authorization": f"Bearer {token}"},
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json(), None
        detail = resp.json().get("detail", f"HTTP {resp.status_code}")
        return None, str(detail)
    except Exception:
        sess = verify_access_token(token)
        if not sess:
            return None, "Authentication required: invalid or missing session token."
        eng = _get_local_audit_engine()
        grounded = build_employee_assistant_context(eng, sess.user_id, query)
        res = ConversationalTEAssistant().reply_grounded(query, grounded, base_ctx=TEContext(**ctx))
        return res.model_dump(), None


def _status_badge(status: str) -> str:
    cls = {
        "APPROVED": "badge-approved",
        "PARTIALLY_APPROVED": "badge-partial",
        "FLAGGED": "badge-flagged",
        "REJECTED": "badge-rejected",
    }.get(status, "badge-flagged")
    return f"<span class='badge {cls}'>{status}</span>"


def _build_roi_pdf(roi: dict) -> bytes:
    """Generate a 1-page PDF Cost-Savings Receipt report using matplotlib."""
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 5.5))
        ax.axis("off")
        lines = [
            "ReimburseIQ — AI Cost-Savings & Audit ROI Receipt",
            "=" * 56,
            f"Total Claims Audited       : {roi['total_claims']}",
            f"Pending Human Reviews      : {roi['pending_human_reviews']}",
            f"Baseline Manual Cost/Claim : INR {roi['baseline_manual_per_claim_inr']:,.2f}",
            f"Total Manual Baseline Cost : INR {roi['total_manual_cost_inr']:,.2f}",
            f"Total Actual AI Agent Cost : INR {roi['total_ai_cost_inr']:,.2f}",
            f"Avg AI Cost / Claim        : INR {roi['avg_ai_cost_per_claim_inr']:,.2f}",
            "-" * 56,
            f"NET MONEY SAVED            : INR {roi['net_money_saved_inr']:,.2f} ({roi['cost_reduction_pct']:.1f}%)",
            f"Turnaround Speedup         : {roi['manual_turnaround_hours']} hours  ->  {roi['ai_avg_turnaround_sec']:.2f} sec",
            "",
            f"Status Breakdown: {roi['status_counts']}",
        ]
        ax.text(
            0.06,
            0.90,
            "\n".join(lines),
            va="top",
            ha="left",
            fontsize=11,
            family="monospace",
            color="#111827",
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


# --- Session State Initialization ---------------------------------------------
def _init_session() -> None:
    defaults = {
        "authenticated": False,
        "auth_token": "",
        "user_role": None,  # "EMPLOYEE" or "HR_ADMIN"
        "user_name": "",
        "user_id": "",
        "employee_level": "L4",
        "employee_level_label": "L4 (Senior Manager)",
        "base_city": "Bengaluru",
        "department": "Engineering",
        "trip_city": "Bengaluru",
        "city_tier": "TIER_1",
        "trip_name": "Bengaluru Client Visit - 3 Days",
        "trip_days": 3,
        "claims": [],
        "pending_audit": None,
        "attached_filename": None,
        "attached_bytes": None,
        "attached_size_kb": 0.0,
        "conversation_id": f"emp-{uuid.uuid4().hex[:6]}",
        "chat_messages": [],
        "receipt_draft": "",
        "selected_claim_id": None,
        "pending_chip": None,
        "quick_prompt_used": False,
        "chat_attached_filename": None,
        "chat_attached_bytes": None,
        "chat_attached_size_kb": 0.0,
        "chat_msg_input": "",
        "selected_category": "ACCOMMODATION",
        "category_items": {},
        "last_query_receipt": None,
        "te_context": TEContext(employee_grade="L4", active_city="Bengaluru", active_tier="Tier 1", trip_days=3).model_dump(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "trip_days_stepper" not in st.session_state:
        st.session_state["trip_days_stepper"] = int(st.session_state["trip_days"])


def _login_user(role: str, name: str, user_id: str, level: str = "L4") -> None:
    level_names = {
        "L1": "L1 (Junior Associate)",
        "L2": "L2 (Associate)",
        "L3": "L3 (Team Lead)",
        "L4": "L4 (Senior Manager)",
        "L5": "L5 (Director)",
    }
    eff_name = name
    eff_level = level
    eff_label = level_names.get(level, "L4 (Senior Manager)")
    eff_city = "Bengaluru"
    eff_dept = "Engineering"
    token = ""

    try:
        resp = requests.post(
            f"{API_BASE_URL}/auth/login",
            json={"user_id": user_id, "pin": "1234" if role == "EMPLOYEE" else "admin123", "role": role},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            token = data.get("access_token", "")
            prof = data.get("profile")
            if prof:
                eff_name = prof.get("employee_name") or name
                eff_level = prof.get("employee_level") or level
                eff_label = prof.get("employee_label") or level_names.get(eff_level, eff_label)
                eff_city = prof.get("base_city") or eff_city
                eff_dept = prof.get("department") or eff_dept
    except Exception:
        pass

    if not token:
        token = create_access_token(user_id, "HR_ADMIN" if role == "HR_ADMIN" else "EMPLOYEE")
        if role == "EMPLOYEE":
            prof = fetch_employee_profile(user_id)
            if prof:
                eff_name = prof.get("employee_name") or name
                eff_level = prof.get("employee_level") or level
                eff_label = prof.get("employee_label") or level_names.get(eff_level, eff_label)
                eff_city = prof.get("base_city") or eff_city
                eff_dept = prof.get("department") or eff_dept

    st.session_state.authenticated = True
    st.session_state.auth_token = token
    st.session_state.user_role = role
    st.session_state.user_name = eff_name
    st.session_state.user_id = user_id
    st.session_state.employee_level = eff_level
    st.session_state.employee_level_label = eff_label
    st.session_state.base_city = eff_city
    st.session_state.department = eff_dept
    st.session_state.te_context["employee_grade"] = eff_level


def _logout_user() -> None:
    st.session_state.authenticated = False
    st.session_state.auth_token = ""
    st.session_state.user_role = None
    st.session_state.user_name = ""
    st.session_state.user_id = ""
    st.session_state.chat_messages = []
    st.session_state.quick_prompt_used = False
    st.session_state.last_query_receipt = None


@st.dialog("Amount Details")
def _show_amount_popup(title: str, amount: float, subtitle: str, details: list[str]) -> None:
    st.markdown(
        f"""
        <div style='padding:8px 4px;'>
          <div style='font-size:0.82rem;color:#6B7280;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;'>{title}</div>
          <div class='mono-num' style='font-size:2.6rem;font-weight:800;color:#111827;margin:6px 0 8px 0;line-height:1.1;'>
            ₹{amount:,.2f}
          </div>
          <div style='font-size:0.88rem;color:#374151;margin-bottom:10px;'>{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for d in details:
        st.markdown(f"- {d}")


_init_session()


# ==============================================================================
# LOGIN LANDING SCREEN (When authenticated is False)
# ==============================================================================
if not st.session_state.authenticated:
    _, center_col, _ = st.columns([1.0, 1.6, 1.0])
    with center_col:
        st.markdown(
            """
            <div class='login-card'>
              <div style='font-size:0.74rem;color:#14532D;letter-spacing:0.06em;font-weight:700;'>
                ENTERPRISE EXPENSE GOVERNANCE
              </div>
              <h2 style='margin:4px 0 4px 0;color:#111827;font-size:1.45rem;'>ReimburseIQ</h2>
              <p style='color:#6B7280;margin-bottom:0;font-size:0.90rem;'>
                Sign in to access deterministic AI receipt auditing or Finance ROI controls.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_emp_login, tab_hr_login = st.tabs(
            ["Employee Login", "HR / Finance Admin Login"]
        )

        with tab_emp_login:
            st.caption("Submit trip expenses, upload receipt photos, inspect audits, and query policy rules.")
            emp_email = st.text_input("Work Email / Employee ID", value="EMP-1042", key="login_emp_id")
            emp_pin = st.text_input("Password / PIN", value="1234", type="password", key="login_emp_pin")
            c_e1, c_e2 = st.columns(2)
            with c_e1:
                if st.button("Sign In as Employee", type="primary", width="stretch"):
                    if emp_email.strip() and emp_pin.strip():
                        _login_user("EMPLOYEE", "Aarav Sharma", emp_email.strip().upper(), level="L4")
                        st.rerun()
                    else:
                        st.error("Please enter your Employee ID and PIN.")
            with c_e2:
                if st.button("Demo Employee (EMP-1042 | L4)", width="stretch"):
                    _login_user("EMPLOYEE", "Aarav Sharma", "EMP-1042", level="L4")
                    st.rerun()

        with tab_hr_login:
            st.caption("Review flagged claims, configure L1–L5 policy caps, and monitor AI cost savings.")
            hr_email = st.text_input("Work Email / Admin ID", value="HR-ADMIN-01", key="login_hr_id")
            hr_pin = st.text_input("Password / PIN", value="admin123", type="password", key="login_hr_pin")
            c_h1, c_h2 = st.columns(2)
            with c_h1:
                if st.button("Sign In as HR Admin", type="primary", width="stretch"):
                    if hr_email.strip() and hr_pin.strip():
                        _login_user("HR_ADMIN", "Priya Nair (Finance Ops)", hr_email.strip().upper())
                        st.rerun()
                    else:
                        st.error("Please enter your Admin ID and PIN.")
            with c_h2:
                if st.button("Demo HR Admin (HR-ADMIN-01)", width="stretch"):
                    _login_user("HR_ADMIN", "Priya Nair (Finance Ops)", "HR-ADMIN-01")
                    st.rerun()
    st.stop()


# ==============================================================================
# AUTHENTICATED WORKSPACE: ENTERPRISE SIDEBAR & COMPACT TOP BAR
# ==============================================================================
roi_summary = fetch_roi()
pending_count = roi_summary["pending_human_reviews"]
is_admin = st.session_state.user_role == "HR_ADMIN"

# Sync employee profile live from HR-managed backend database on every rerun
if not is_admin and st.session_state.user_id:
    _live_prof = fetch_employee_profile(st.session_state.user_id)
    if _live_prof:
        st.session_state.user_name = _live_prof.get("employee_name") or st.session_state.user_name
        st.session_state.employee_level = _live_prof.get("employee_level") or st.session_state.employee_level
        st.session_state.employee_level_label = _live_prof.get("employee_label") or st.session_state.employee_level_label
        st.session_state.base_city = _live_prof.get("base_city") or st.session_state.base_city
        st.session_state.department = _live_prof.get("department") or st.session_state.department
        st.session_state.te_context["employee_grade"] = st.session_state.employee_level

with st.sidebar:
    st.markdown(
        """
        <div class='sidebar-brand'>
          <div class='brand-mark'>r.</div>
          <div>
            <div style='font-weight:700;font-size:1.05rem;color:#FFFFFF;line-height:1.1;'>ReimburseIQ</div>
            <div style='font-size:0.65rem;letter-spacing:0.08em;color:#86EFAC;font-weight:600;'>EXPENSE MANAGEMENT</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    ws_sub = "Finance Admin workspace" if is_admin else "Employee workspace"
    st.markdown(
        f"""
        <div class='sidebar-ws-card'>
          <div style='display:flex;align-items:center;gap:10px;'>
            <div style='width:28px;height:28px;border-radius:999px;background:#2A4D3E;color:#E5E7EB;display:flex;align-items:center;justify-content:center;font-size:0.72rem;font-weight:700;'>AC</div>
            <div>
              <div style='font-size:0.84rem;font-weight:600;color:#FFFFFF;'>Acme Corporation</div>
              <div style='font-size:0.72rem;color:#9CA3AF;'>{ws_sub}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='font-size:0.75rem;color:#D1D5DB;font-weight:700;letter-spacing:0.06em;margin:10px 0 6px 0;'>QUICK ACTIONS</div>", unsafe_allow_html=True)
    if st.button("Clear Form", key="sb_clear", width="stretch"):
        st.session_state.pending_audit = None
        st.session_state.receipt_draft = ""
        st.session_state.attached_filename = None
        st.session_state.attached_bytes = None
        st.session_state.attached_size_kb = 0.0
        st.session_state.chat_messages = []
        st.session_state.quick_prompt_used = False
        st.rerun()

    if st.button("Back to Overview", key="sb_auto_return", width="stretch"):
        st.session_state.pending_audit = None
        st.session_state.selected_claim_id = None
        st.rerun()

    # Pending Review item in BROWN, visible ONLY to Employee Level 4 Senior (L4) or HR Admin
    if is_admin or st.session_state.employee_level == "L4":
        st.markdown(
            f"""
            <div style='background:#4A2E1B;border:1px solid #784B2A;border-radius:10px;padding:10px 12px;margin:8px 0;'>
              <div style='font-size:0.70rem;color:#FDE68A;font-weight:700;letter-spacing:0.06em;'>PENDING REVIEW</div>
              <div class='mono-num' style='font-size:0.95rem;font-weight:700;color:#FEF3C7;margin-top:2px;'>
                {pending_count} claim(s) awaiting HR
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:90px;'></div>", unsafe_allow_html=True)
    st.divider()
    st.markdown(
        """
        <div style='font-size:0.70rem;color:#9CA3AF;font-weight:700;letter-spacing:0.06em;margin-bottom:6px;'>INBOX & FEATURES</div>
        <div class='sidebar-ws-card' style='font-size:0.78rem;color:#D1D5DB;line-height:1.6;'>
          <div>• AI Reimbursement Inbox</div>
          <div>• Travel &amp; Audit Rules (Company)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    role_badge_html = (
        "<span class='badge badge-admin'>HR ADMIN</span>"
        if is_admin
        else f"<span class='badge badge-approved'>EMPLOYEE · {st.session_state.employee_level}</span>"
    )
    st.markdown(
        f"""
        <div class='sidebar-ws-card'>
          <div style='display:flex;justify-content:space-between;align-items:center;gap:6px;'>
            <strong style='color:#FFFFFF;font-size:0.86rem;'>{st.session_state.user_name}</strong>
            {role_badge_html}
          </div>
          <div class='mono-num' style='font-size:0.75rem;color:#9CA3AF;margin-top:4px;'>
            ID: {st.session_state.user_id}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Sign Out", key="sb_logout", width="stretch"):
        _logout_user()
        st.rerun()

cost_opt = True

# Compact Enterprise Top Bar with Breadcrumbs, Locked Company-Assigned Level & Profile
workspace_label = "Finance & HR Admin" if is_admin else "Expense Dashboard"
initials = "".join(p[0] for p in st.session_state.user_name.split()[:2]).upper() or "RI"
role_sub = "HR Admin" if is_admin else f"Employee · {st.session_state.employee_level}"
locked_level_pill = (
    "<span class='badge badge-admin'>Role: HR / Finance Admin</span>"
    if is_admin
    else f"<span class='badge badge-approved'>Employee Level: {st.session_state.employee_level_label} • Company Assigned</span>"
)
notif_badge = (
    f"<span class='badge badge-flagged'>{pending_count} Pending Review</span>"
    if pending_count > 0
    else "<span class='badge badge-approved'>All Verified</span>"
)
st.markdown(
    f"""
    <div class='topbar'>
      <div class='breadcrumbs'>Workspace / <strong>{workspace_label}</strong></div>
      <div style='display:flex;align-items:center;gap:10px;flex-wrap:wrap;'>
        {locked_level_pill}
        {notif_badge}
        <div style='display:flex;align-items:center;gap:8px;border-left:1px solid #EAE8E1;padding-left:10px;'>
          <div class='avatar-circle'>{initials}</div>
          <div style='line-height:1.15;'>
            <div style='font-size:0.80rem;font-weight:600;color:#111827;'>{st.session_state.user_name}</div>
            <div style='font-size:0.70rem;color:#6B7280;'>{role_sub}</div>
          </div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# PORTAL 1: EMPLOYEE EXPENSE & TRAVEL AUDIT PORTAL
# ==============================================================================
if not is_admin:
    st.markdown("### Expense Dashboard")
    st.caption("Upload receipts, check your trip limits, and ask questions about your expenses.")

    active_trip_id = "TRIP-BLR-2026"
    tab_audit, tab_chat = st.tabs(["Submit & Track", "Expense Assistant"])

    # --- Tab 1: 3-Panel Expense Workspace ------------------------------------
    with tab_audit:
        claims_all = fetch_claims()
        col_left, col_center, col_right = st.columns([1.05, 1.25, 1.55], gap="medium")

        # === LEFT PANEL: Add a Receipt ========================================
        with col_left:
            st.markdown("<div class='fintech-card'><strong style='font-size:1rem;'>Add a Receipt</strong>", unsafe_allow_html=True)

            city_choices = [
                "Bengaluru", "Mumbai", "Delhi NCR", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad",
                "Jaipur", "Lucknow", "Chandigarh", "Kochi", "Indore", "Surat", "Coimbatore", "Nagpur", "Bhopal",
                "Visakhapatnam", "Mysuru", "Bhubaneswar", "Guwahati", "Other (Custom City)",
            ]
            chosen_city = st.selectbox(
                "City",
                city_choices,
                index=city_choices.index(st.session_state.trip_city) if st.session_state.trip_city in city_choices else 0,
            )
            if chosen_city == "Other (Custom City)":
                custom_city = st.text_input("Enter City Name", value="Sitapur")
                raw_city = custom_city.strip() or "Sitapur"
            else:
                raw_city = chosen_city

            canon_city, auto_tier = map_city_to_tier(raw_city)
            st.session_state.trip_city = canon_city
            st.session_state.city_tier = auto_tier
            tier_display = auto_tier.replace("_", "-").title()

            pol_cfg = fetch_policy()
            cap_bucket = "metro" if auto_tier == "TIER_1" else "non_metro"
            lv = st.session_state.employee_level
            lodging_cap = float(pol_cfg[f"{cap_bucket}_accommodation_caps"].get(lv, 6000.0))
            da_cap = float(pol_cfg[f"{cap_bucket}_da_caps"].get(lv, 2400.0))

            st.markdown(
                f"<div style='margin:4px 0 10px 0;'>"
                f"<span class='badge badge-approved'>{tier_display} City (Auto-detected)</span> "
                f"<span class='mono-num' style='font-size:0.76rem;color:#4B5563;'>Hotel ₹{lodging_cap:,.0f}/n · DA ₹{da_cap:,.0f}/d</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

            def _sync_trip_days() -> None:
                st.session_state.trip_days = int(st.session_state.trip_days_stepper)

            st.markdown("<div style='margin-top:6px;font-size:0.78rem;font-weight:600;color:#374151;'>Trip Duration</div>", unsafe_allow_html=True)
            st.number_input(
                "Trip Days",
                min_value=1,
                max_value=60,
                key="trip_days_stepper",
                on_change=_sync_trip_days,
            )

            # Compact Pin / Paperclip Upload Control (replaces large drag-and-drop box)
            with st.popover("📎 Attach Receipt", width="stretch"):
                up_file = st.file_uploader(
                    "Select receipt image, PDF, or text",
                    type=["png", "jpg", "jpeg", "pdf", "txt", "md"],
                    key="compact_receipt_upload",
                    label_visibility="collapsed",
                )
                if up_file is not None:
                    f_bytes = up_file.getvalue()
                    st.session_state.attached_filename = up_file.name
                    st.session_state.attached_bytes = f_bytes
                    st.session_state.attached_size_kb = round(len(f_bytes) / 1024.0, 1)
                    if up_file.name.lower().endswith((".txt", ".md")):
                        st.session_state.receipt_draft = f_bytes.decode("utf-8", errors="ignore")

                pasted = st.text_area(
                    "Or paste invoice/receipt text",
                    value=st.session_state.receipt_draft,
                    height=130,
                    key="compact_receipt_text",
                )
                st.session_state.receipt_draft = pasted

            # Compact attached file chip with remove ×
            if st.session_state.attached_filename:
                chip_c1, chip_c2 = st.columns([4.5, 1.0])
                chip_c1.markdown(
                    f"<div class='rule-pill' style='width:100%;padding:5px 8px;'>"
                    f"📎 {st.session_state.attached_filename} · {st.session_state.attached_size_kb} KB"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if chip_c2.button("×", key="remove_attachment"):
                    st.session_state.attached_filename = None
                    st.session_state.attached_bytes = None
                    st.session_state.attached_size_kb = 0.0
                    st.rerun()

            run_audit_clicked = st.button("Check Receipt", type="primary", width="stretch")
            submit_clicked = st.button(
                "Save Expense",
                disabled=(st.session_state.pending_audit is None),
                width="stretch",
            )
            st.markdown("</div>", unsafe_allow_html=True)

            def _build_audit_req() -> AuditSubmitRequest:
                txt = st.session_state.receipt_draft.strip()
                if not txt and st.session_state.attached_filename:
                    txt = f"[Uploaded Receipt: {st.session_state.attached_filename}]"
                return AuditSubmitRequest(
                    receipt_text=txt,
                    employee_id=st.session_state.user_id,
                    employee_grade=st.session_state.employee_level,
                    city=canon_city,
                    city_tier=auto_tier,
                    trip_days=st.session_state.trip_days,
                    trip_id=active_trip_id,
                    trip_name=st.session_state.trip_name,
                )

            if run_audit_clicked:
                has_txt = bool(st.session_state.receipt_draft.strip())
                has_file = st.session_state.attached_bytes is not None
                if not has_txt and not has_file:
                    st.warning("No receipt found. Attach a receipt file or paste the receipt text above, then click Check Receipt.")
                else:
                    req_obj = _build_audit_req()
                    eng = _get_local_audit_engine()
                    img_b = (
                        st.session_state.attached_bytes
                        if (st.session_state.attached_filename or "").lower().endswith((".png", ".jpg", ".jpeg"))
                        else None
                    )
                    try:
                        preview = eng.inspect_receipt(
                            req_obj,
                            image_bytes=img_b,
                            filename=st.session_state.attached_filename or "receipt.txt",
                        )
                        if preview.extracted_data.is_blurry:
                            st.session_state.pending_audit = None
                            st.error("Photo is too blurry. Please upload a clear photo.")
                        else:
                            st.session_state.pending_audit = preview.model_dump()
                            st.rerun()
                    except ReceiptExtractionError as exc:
                        st.session_state.pending_audit = None
                        st.error(str(exc))

            if submit_clicked and st.session_state.pending_audit is not None:
                req_obj = _build_audit_req()
                eng = _get_local_audit_engine()
                img_b = (
                    st.session_state.attached_bytes
                    if (st.session_state.attached_filename or "").lower().endswith((".png", ".jpg", ".jpeg"))
                    else None
                )
                saved = eng.submit_claim(
                    req_obj,
                    image_bytes=img_b,
                    filename=st.session_state.attached_filename or "receipt.txt",
                )
                st.session_state.selected_claim_id = saved.claim_id
                st.session_state.pending_audit = None
                st.session_state.attached_filename = None
                st.session_state.attached_bytes = None
                st.session_state.attached_size_kb = 0.0
                st.session_state.receipt_draft = ""
                st.rerun()

        # === CENTER PANEL: ML Receipt Inspector ===============================
        with col_center:
            st.markdown("<div class='fintech-card'><strong style='font-size:1rem;'>Receipt Details</strong>", unsafe_allow_html=True)

            insp = st.session_state.pending_audit
            if insp is None and claims_all:
                sel_id = st.session_state.selected_claim_id
                insp = next((c for c in claims_all if c["claim_id"] == sel_id), claims_all[0])

            if insp is None:
                st.info("Attach a receipt on the left and click **Check Receipt** to see its breakdown.")
            else:
                ext = insp["extracted_data"]
                aud = insp["audit_result"]
                rules = set(aud.get("triggered_rules", []))
                is_preview = st.session_state.pending_audit is not None and insp["claim_id"] == st.session_state.pending_audit["claim_id"]

                status_sym = {
                    "APPROVED": ("Approved", "badge-approved"),
                    "PARTIALLY_APPROVED": ("Partially Approved", "badge-partial"),
                    "FLAGGED": ("Flagged", "badge-flagged"),
                    "REJECTED": ("Rejected", "badge-rejected"),
                }.get(aud["status"], ("Flagged", "badge-flagged"))

                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;align-items:center;margin:6px 0 10px 0;'>"
                    f"<span class='mono-num' style='font-weight:700;color:#111827;'>{insp['claim_id']} · {ext.get('merchant_name') or 'Unknown Merchant'}</span>"
                    f"<span class='badge {status_sym[1]}'>{status_sym[0]}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                sc1, sc2, sc3 = st.columns(3)
                if sc1.button(f"Total\n₹{ext['total_amount']:,.0f}", key="pop_total", width="stretch"):
                    _show_amount_popup(
                        "Total Claimed Amount",
                        float(ext["total_amount"]),
                        f"{insp['claim_id']} · {ext.get('merchant_name') or 'Unknown'}",
                        [
                            f"Subtotal: ₹{ext.get('subtotal', 0.0):,.2f}",
                            f"Tax / GST: ₹{ext.get('tax_gst', 0.0):,.2f}",
                            f"Category: {ext['category']}",
                        ],
                    )
                if sc2.button(f"Approved\n₹{aud['approved_amount']:,.0f}", key="pop_app", width="stretch"):
                    _show_amount_popup(
                        "Approved Payout Amount",
                        float(aud["approved_amount"]),
                        f"{insp['claim_id']} · Status: {aud['status']}",
                        [
                            f"Total Claimed: ₹{ext['total_amount']:,.2f}",
                            f"Audit Reasoning: {aud['audit_reasoning']}",
                        ],
                    )
                if sc3.button(f"Deducted\n₹{aud['deducted_amount']:,.0f}", key="pop_ded", width="stretch"):
                    _show_amount_popup(
                        "Deducted Amount",
                        float(aud["deducted_amount"]),
                        f"{insp['claim_id']} · Non-Reimbursable / Over-Cap",
                        [
                            f"Triggered Rules: {', '.join(aud.get('triggered_rules') or ['None'])}",
                            f"Audit Reasoning: {aud['audit_reasoning']}",
                        ],
                    )

                time_disp = f" · <strong>Time:</strong> {ext.get('receipt_time')}" if ext.get("receipt_time") else ""
                st.markdown(
                    f"<div class='mono-num' style='font-size:0.78rem;color:#374151;margin:8px 0;line-height:1.6;'>"
                    f"<strong>GSTIN:</strong> {ext.get('gstin') or 'MISSING'}<br/>"
                    f"<strong>Invoice / Order:</strong> {ext.get('invoice_number') or 'N/A'} · <strong>Date:</strong> {ext.get('date') or 'N/A'}{time_disp}<br/>"
                    f"<strong>Category:</strong> {ext['category']} · <strong>City:</strong> {insp.get('city', 'Bengaluru')} ({insp.get('city_tier', 'TIER_1')})"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                # 4 Automated Audit Checks (never show "Pass" on missing input or fake tampering %)
                cs = ext.get("check_statuses") or {}
                tamper_lbl = cs.get("tampering") or (
                    "Not checked"
                    if not ext.get("tampering_detector_ran")
                    else ("Tampered" if ext.get("tampering_detected") else "EXIF Check: Clean")
                )
                checks = [
                    ("1. GSTIN, Invoice & Deduplication", cs.get("dedup") or (
                        "Not checked" if (not ext.get("invoice_number") and not ext.get("merchant_name"))
                        else ("Duplicate Blocked" if "RULE_05_DUPLICATE" in rules else ("Flagged (Repeat)" if "RULE_REPEAT_BILLING_ANOMALY" in rules else "Pass"))
                    )),
                    ("2. Authenticity & GSTIN Format", cs.get("gstin") or (
                        "Not checked" if (ext.get("total_amount", 0) <= 0 and not ext.get("gstin"))
                        else ("Invalid / Missing" if "RULE_04_GST_COMPLIANCE" in rules else "Pass")
                    )),
                    ("3. Document Tampering Detection", tamper_lbl),
                    ("4. Policy & Math Compliance", cs.get("policy") or (
                        "Not checked" if (ext.get("total_amount", 0) <= 0 and not ext.get("line_items"))
                        else ("Flagged" if ("RULE_MATH_CHECK" in rules or "RULE_RECONCILIATION_MISMATCH" in rules or not ext.get("math_verified")) else "Pass")
                    )),
                ]
                for lbl, res_txt in checks:
                    if res_txt == "Not checked":
                        pill_cls = "badge-flagged"
                    elif "Pass" in res_txt or "Clean" in res_txt:
                        pill_cls = "badge-approved"
                    elif "Blocked" in res_txt or "Tampered" in res_txt:
                        pill_cls = "badge-rejected"
                    else:
                        pill_cls = "badge-flagged"
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;align-items:center;padding:5px 0;border-bottom:1px solid #F1EFEA;font-size:0.80rem;'>"
                        f"<span style='color:#374151;'>{lbl}</span>"
                        f"<span class='badge {pill_cls}'>{res_txt}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                # Line items for THIS claimed item only (#12)
                li_list = ext.get("line_items") or []
                if li_list:
                    li_html = "".join(
                        f"<div style='display:flex;justify-content:space-between;font-size:0.76rem;padding:3px 0;color:#374151;'>"
                        f"<span>{'[Restricted] ' if li.get('is_restricted') else ''}{li.get('item_name') or li.get('item') or 'Item'}</span>"
                        f"<span class='mono-num'>₹{float(li.get('amount', 0)):,.2f}</span></div>"
                        for li in li_list
                    )
                    st.markdown(
                        f"<div style='margin:6px 0;padding:6px 8px;background:#F9F8F5;border:1px solid #EAE8E1;border-radius:6px;'>"
                        f"<div style='font-size:0.70rem;font-weight:700;color:#6B7280;margin-bottom:4px;'>ITEMIZED BREAKDOWN</div>"
                        f"{li_html}</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown(f"<p style='font-size:0.82rem;color:#4B5563;margin-top:8px;'>{aud['audit_reasoning']}</p>", unsafe_allow_html=True)
                if is_preview:
                    st.caption("Preview ready — click Submit Claim on the left to save to Business Trip Bundle.")

                # Consistent Audit Cost matching chat & ledger
                audit_cost_val = float(insp.get("ai_cost_inr", 0.0))
                st.markdown(
                    f"<div style='margin-top:8px;padding-top:6px;border-top:1px dashed #E2E0D8;font-size:0.78rem;color:#4B5563;' class='mono-num'>"
                    f"Audit Cost: ₹{audit_cost_val:.2f} vs Manual: ₹{float(insp.get('manual_baseline_inr', 250.0)):,.0f}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        # === RIGHT PANEL: Business Trip Bundle - Claims & Audits ==============
        with col_right:
            st.markdown("<div class='fintech-card'><strong style='font-size:1rem;'>Your Trip Expenses</strong>", unsafe_allow_html=True)

            tot_exp = sum(c["extracted_data"]["total_amount"] for c in claims_all)
            tot_app = sum(c["audit_result"]["approved_amount"] for c in claims_all if c["audit_result"]["status"] in ("APPROVED", "PARTIALLY_APPROVED"))
            cnt_flag = sum(1 for c in claims_all if c["audit_result"]["status"] == "FLAGGED")
            cnt_rej = sum(1 for c in claims_all if c["audit_result"]["status"] == "REJECTED")

            st.markdown(
                f"<div style='display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin:8px 0 12px 0;'>"
                f"<div style='background:#FFFFFF;border:1px solid #E5E7EB;border-radius:8px;padding:8px 10px;'>"
                f"<div style='font-size:0.70rem;color:#6B7280;'>Total Expense</div>"
                f"<div class='mono-num' style='font-size:1.05rem;font-weight:700;color:#111827;'>₹{tot_exp:,.0f}</div></div>"
                f"<div style='background:#FFFFFF;border:1px solid #E5E7EB;border-radius:8px;padding:8px 10px;'>"
                f"<div style='font-size:0.70rem;color:#6B7280;'>Approved</div>"
                f"<div class='mono-num' style='font-size:1.05rem;font-weight:700;color:#15803D;'>₹{tot_app:,.0f}</div></div>"
                f"<div style='background:#FFFFFF;border:1px solid #E5E7EB;border-radius:8px;padding:8px 10px;'>"
                f"<div style='font-size:0.70rem;color:#6B7280;'>Flagged (HR)</div>"
                f"<div class='mono-num' style='font-size:1.05rem;font-weight:700;color:#B45309;'>{cnt_flag}</div></div>"
                f"<div style='background:#FFFFFF;border:1px solid #E5E7EB;border-radius:8px;padding:8px 10px;'>"
                f"<div style='font-size:0.70rem;color:#6B7280;'>Rejected</div>"
                f"<div class='mono-num' style='font-size:1.05rem;font-weight:700;color:#B91C1C;'>{cnt_rej}</div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if not claims_all:
                st.info("No claims submitted yet.")
            else:
                displayed_claims = claims_all[:10]
                bundle_rows = []
                for c in displayed_claims:
                    ext = c["extracted_data"]
                    aud = c["audit_result"]
                    st_code = aud["status"]
                    if st_code in ("APPROVED", "PARTIALLY_APPROVED"):
                        a_lbl = "Approved"
                        c_status = "Claimed"
                    elif st_code == "FLAGGED":
                        a_lbl = "Flagged"
                        c_status = "Pending HR"
                    else:
                        a_lbl = "Rejected"
                        c_status = "Not Claimed"

                    merchant_city = f"{(ext.get('merchant_name') or 'Unknown')[:20]} · {c.get('city', 'BLR')}"
                    gst_inv = (ext.get("gstin") or ext.get("invoice_number") or "—")[:15]
                    bundle_rows.append(
                        {
                            "Date": ext.get("date") or "—",
                            "Category": ext["category"],
                            "Merchant & City": merchant_city,
                            "GSTIN / Invoice": gst_inv,
                            "Amount": f"₹{ext['total_amount']:,.0f}",
                            "Audit Status": a_lbl,
                            "Claim Status": c_status,
                            "Inspect": f"🔍 {c['claim_id']}",
                        }
                    )

                sel_evt = st.dataframe(
                    pd.DataFrame(bundle_rows),
                    width="stretch",
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    key="bundle_df_select",
                )
                sel_rows = sel_evt.selection.rows if sel_evt and getattr(sel_evt, "selection", None) else []
                if sel_rows:
                    picked_cid = displayed_claims[sel_rows[0]]["claim_id"]
                    if st.session_state.selected_claim_id != picked_cid or st.session_state.pending_audit is not None:
                        st.session_state.pending_audit = None
                        st.session_state.selected_claim_id = picked_cid
                        st.rerun()

                # Inline HR Approve/Reject for selected FLAGGED item
                chosen_cid = st.session_state.selected_claim_id or claims_all[0]["claim_id"]
                chosen_obj = next((c for c in claims_all if c["claim_id"] == chosen_cid), claims_all[0])
                if chosen_obj["audit_result"]["status"] == "FLAGGED":
                    ac3, ac4 = st.columns(2)
                    if ac3.button(f"Approve {chosen_obj['claim_id']}", key="bundle_hr_app", type="primary", width="stretch"):
                        review_claim_api(chosen_obj["claim_id"], {"action": "approve_override", "reviewer_notes": "HR approved inline"})
                        st.rerun()
                    if ac4.button(f"Reject {chosen_obj['claim_id']}", key="bundle_hr_rej", width="stretch"):
                        review_claim_api(chosen_obj["claim_id"], {"action": "reject_claim", "reviewer_notes": "HR rejected inline"})
                        st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)

    # --- Tab 2: Expense Assistant -------------------------------------------
    with tab_chat:
        st.markdown("#### Expense Assistant")
        st.caption(
            f"Ask about your trip limits, expenses, or attach a receipt photo · Level: {st.session_state.employee_level}"
        )

        # Full-Width Inbox Chat Container (expands to full box height when quick prompt clicked)
        with st.container(border=True):
            box_h = 520 if st.session_state.quick_prompt_used else 360
            chat_box = st.container(height=box_h)
            with chat_box:
                if not st.session_state.chat_messages:
                    st.info("Attach a receipt photo using 📎 below or select a quick prompt to begin.")
                for m in st.session_state.chat_messages:
                    with st.chat_message(m["role"]):
                        if m.get("image_bytes"):
                            st.image(m["image_bytes"], width=220)
                        st.markdown(m["content"])
                        if m.get("meta"):
                            st.caption(m["meta"])

            if not st.session_state.quick_prompt_used:
                st.markdown("**Quick Prompts**")
                chip_cols = st.columns(2)
                chips = [
                    "How much have I spent in this trip so far?",
                    "Check my remaining daily allowance",
                    "Explain why my claim was deducted or flagged",
                    "What documents are required for hotel & cab claims?",
                ]
                for idx, chip_txt in enumerate(chips):
                    if chip_cols[idx % 2].button(chip_txt, key=f"chip_{idx}", width="stretch"):
                        st.session_state.pending_chip = chip_txt
                        st.session_state.quick_prompt_used = True
                        st.rerun()

            # WhatsApp/ChatGPT-style Sleek Unified Pill Composer
            st.markdown(
                """
                <style>
                div.st-key-pill_composer_box {
                    background: #202C33 !important;
                    border: 1px solid #2F3B43 !important;
                    border-radius: 9999px !important;
                    padding: 4px 14px !important;
                }
                div.st-key-pill_composer_box input,
                div.st-key-pill_composer_box .stTextInput input,
                div.st-key-pill_composer_box input[data-testid="stTextInputField"] {
                    background: transparent !important;
                    background-color: transparent !important;
                    color: #F3F4F6 !important;
                    border: none !important;
                    box-shadow: none !important;
                }
                div.st-key-pill_composer_box input::placeholder {
                    color: #9CA3AF !important;
                }
                div.st-key-pill_composer_box .react-aria-TextField,
                div.st-key-pill_composer_box div[data-testid="stTextInputRootElement"],
                div.st-key-pill_composer_box div[data-testid="stTextInputRootElement"] > div {
                    background: transparent !important;
                    background-color: transparent !important;
                    border: none !important;
                    box-shadow: none !important;
                }
                div.st-key-pill_composer_box button[data-testid="stPopoverButton"] {
                    background: transparent !important;
                    border: none !important;
                    color: #E5E7EB !important;
                }
                div.st-key-pill_composer_box button[data-testid="stPopoverButton"] svg,
                div.st-key-pill_composer_box button[data-testid="stPopoverButton"] span {
                    color: #E5E7EB !important;
                    fill: #E5E7EB !important;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )
            with st.container(border=True, key="pill_composer_box"):
                if st.session_state.chat_attached_filename:
                    fc1, fc2 = st.columns([5.0, 0.7])
                    fc1.markdown(
                        f"<div class='rule-pill' style='padding:4px 10px;'>"
                        f"📎 {st.session_state.chat_attached_filename} · {st.session_state.chat_attached_size_kb} KB"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    if fc2.button("×", key="chat_remove_file"):
                        st.session_state.chat_attached_filename = None
                        st.session_state.chat_attached_bytes = None
                        st.session_state.chat_attached_size_kb = 0.0
                        st.rerun()

                in_att, in_txt, in_send = st.columns([0.55, 4.85, 0.80])
                with in_att:
                    with st.popover("", icon=":material/attach_file:", help="Add photos & files"):
                        chat_upload = st.file_uploader(
                            "Add photos & files · Upload from computer",
                            type=["png", "jpg", "jpeg", "pdf"],
                            key="chat_receipt_uploader",
                        )
                        if chat_upload is not None:
                            new_bytes = chat_upload.getvalue()
                            is_new_file = st.session_state.chat_attached_filename != chat_upload.name
                            st.session_state.chat_attached_filename = chat_upload.name
                            st.session_state.chat_attached_bytes = new_bytes
                            st.session_state.chat_attached_size_kb = round(len(new_bytes) / 1024.0, 1)
                            if is_new_file:
                                st.session_state.chat_msg_input = "Analyze receipt photo"
                                st.rerun()

                if st.session_state.pop("clear_chat_msg_input", False):
                    st.session_state.chat_msg_input = ""

                user_msg_text = in_txt.text_input(
                    "Message",
                    key="chat_msg_input",
                    placeholder="Type a message",
                    label_visibility="collapsed",
                )
                send_clicked = in_send.button("➤", key="chat_send_btn", type="primary", width="stretch", help="Send message")

            q_input = None
            if st.session_state.pending_chip:
                q_input = st.session_state.pending_chip
                st.session_state.pending_chip = None
            elif send_clicked:
                if st.session_state.chat_attached_bytes is not None:
                    raw_b = st.session_state.chat_attached_bytes
                    fname = st.session_state.chat_attached_filename or "receipt.png"
                    msg_lbl = (user_msg_text or "Analyze receipt photo").strip()
                    thumb_b = None
                    if fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                        thumb_b, _, _ = preprocess_receipt_image(raw_b)
                    st.session_state.quick_prompt_used = True
                    st.session_state.chat_messages.append(
                        {
                            "role": "user",
                            "content": f"{msg_lbl} (`{fname}`)",
                            "image_bytes": thumb_b,
                        }
                    )
                    try:
                        audited = submit_image_audit(
                            file_bytes=raw_b,
                            filename=fname,
                            employee_id=st.session_state.user_id,
                            employee_grade=st.session_state.employee_level,
                            city_tier=st.session_state.city_tier,
                            trip_days=st.session_state.trip_days,
                            trip_id=active_trip_id,
                            trip_name=st.session_state.trip_name,
                        )
                        ext = audited["extracted_data"]
                        aud = audited["audit_result"]
                        if ext.get("is_blurry"):
                            st.session_state.chat_messages.append(
                                {
                                    "role": "assistant",
                                    "content": "Photo is too blurry. Please upload a clear photo.",
                                    "meta": f"Quality Check · Grade: {st.session_state.employee_level}",
                                }
                            )
                        else:
                            st.session_state.selected_claim_id = audited["claim_id"]
                            reply_txt = (
                                f"**{audited['claim_id']}** ({ext.get('merchant_name')}) → **{aud['status']}**  \n"
                                f"Approved: **₹{aud['approved_amount']:,.2f}** | Deducted: **₹{aud['deducted_amount']:,.2f}**  \n"
                                f"{audited['employee_response']} "
                                + (" ".join(f"`[{r}]`" for r in aud["triggered_rules"]))
                            )
                            st.session_state.chat_messages.append(
                                {
                                    "role": "assistant",
                                    "content": reply_txt,
                                    "meta": f"Multimodal Receipt Audit · Grade: {st.session_state.employee_level} · Cost ₹{audited['ai_cost_inr']:.2f}",
                                }
                            )
                    except Exception as exc:
                        err_txt = str(exc)
                        if not err_txt.startswith("Extraction failed"):
                            err_txt = f"Extraction failed: {err_txt}"
                        st.session_state.chat_messages.append(
                            {
                                "role": "assistant",
                                "content": err_txt,
                                "meta": f"Receipt Audit Error · Grade: {st.session_state.employee_level}",
                            }
                        )
                    st.session_state.chat_attached_filename = None
                    st.session_state.chat_attached_bytes = None
                    st.session_state.chat_attached_size_kb = 0.0
                    st.session_state.clear_chat_msg_input = True
                    st.rerun()
                elif user_msg_text.strip():
                    q_input = user_msg_text.strip()
                    st.session_state.clear_chat_msg_input = True

            if q_input:
                st.session_state.quick_prompt_used = True
                st.session_state.chat_messages.append({"role": "user", "content": q_input})
                claims_now = fetch_claims()
                low_q = q_input.lower()
                level = st.session_state.employee_level
                tier = st.session_state.city_tier
                pol = fetch_policy()

                if "why" in low_q and ("deduct" in low_q or "flag" in low_q) and claims_now:
                    flagged = [
                        c for c in claims_now if c["audit_result"]["status"] in ("FLAGGED", "PARTIALLY_APPROVED", "REJECTED")
                    ]
                    target = flagged[0] if flagged else claims_now[0]
                    aud = target["audit_result"]
                    rules_str = " ".join(f"`[{r}]`" for r in aud["triggered_rules"]) or "`[POLICY_PASS]`"
                    ans = (
                        f"For **{target['claim_id']}** ({target['extracted_data'].get('merchant_name')}), "
                        f"status is **{aud['status']}** (Approved: `₹{aud['approved_amount']:,.2f}`, "
                        f"Deducted: `₹{aud['deducted_amount']:,.2f}`). {aud['audit_reasoning']} {rules_str}"
                    )
                    st.session_state.chat_messages.append(
                        {
                            "role": "assistant",
                            "content": ans,
                            "meta": f"Grounded in retrieved_claim_data · Grade: {level} · ₹0.0000",
                        }
                    )
                elif "remaining" in low_q and ("daily allowance" in low_q or "meal" in low_q):
                    da_map = pol["metro_da_caps"] if tier in ("METRO", "TIER_1") else pol["non_metro_da_caps"]
                    da_cap = float(da_map.get(level, 3000.0))
                    da_used = sum(
                        c["audit_result"]["approved_amount"]
                        for c in claims_now
                        if c["extracted_data"]["category"] == "DAILY_ALLOWANCE"
                    )
                    rem = max(0.0, da_cap - da_used)
                    ans = (
                        f"For **{level} ({tier})**, your Daily Allowance cap is **₹{da_cap:,.2f}/day**.\n"
                        f"- Approved `DAILY_ALLOWANCE` claims so far: **₹{da_used:,.2f}**\n"
                        f"- Remaining daily allowance: **₹{rem:,.2f}**"
                    )
                    st.session_state.chat_messages.append(
                        {
                            "role": "assistant",
                            "content": ans,
                            "meta": f"Grounded in L1–L5 Policy + Claims · Grade: {level} · ₹0.0000",
                        }
                    )
                elif any(
                    kw in low_q
                    for kw in (
                        "international", "abroad", "wfh", "ergonomic", "broadband",
                        "relocation", "certification", "weather", "visa",
                    )
                ):
                    res = query_assistant(
                        {
                            "query": q_input,
                            "conversation_id": st.session_state.conversation_id,
                            "cost_optimization_enabled": cost_opt,
                        }
                    )
                    st.session_state.last_query_receipt = res
                    rcpt = res["cost_receipt"]
                    st.session_state.chat_messages.append(
                        {
                            "role": "assistant",
                            "content": res["answer"],
                            "meta": f"{res['tier_label']} · Grade: {level} · Cost ₹{rcpt['total_cost_inr']:.4f} (saved {rcpt['savings_pct']:.1f}%)",
                        }
                    )
                else:
                    te_ctx = dict(st.session_state.te_context)
                    te_res, err_msg = grounded_te_assistant(st.session_state.auth_token, q_input, te_ctx)
                    if err_msg or not te_res:
                        st.error(f"Assistant error: {err_msg or 'Could not load grounded employee context.'}")
                    else:
                        st.session_state.te_context = te_res["context"]
                        c_ids = te_res.get("used_claim_ids") or []
                        src_note = f"Saved Profile ({te_res['grade']})" if te_res.get("used_saved_profile") else f"Grade: {level}"
                        if c_ids:
                            src_note += f" · {len(c_ids)} claim(s)"
                        st.session_state.chat_messages.append(
                            {
                                "role": "assistant",
                                "content": te_res["answer"],
                                "meta": f"T&E Copilot · {src_note} · City: {te_res['city_resolved'] or 'Pending'} ({te_res['city_tier'] or '—'}) · ₹0.0000",
                            }
                        )
                st.rerun()


# ==============================================================================
# PORTAL 2: HR & FINANCE ADMIN PORTAL
# ==============================================================================
else:
    st.markdown("### HR & Finance Admin Portal")
    st.caption("Audit flagged claims, tune L1–L5 policy thresholds, and monitor AI ROI.")

    tab_roi, tab_queue, tab_policy, tab_sim, tab_hr_emp = st.tabs(
        [
            "AI Cost-Savings Receipt",
            f"Human Review Queue ({pending_count})",
            "Live Policy Configurator",
            "Enterprise Scale Simulator",
            "Employee Management (HR Only)",
        ]
    )

    # --- Tab 1: Hero AI Cost-Savings Receipt ----------------------------------
    with tab_roi:
        roi = fetch_roi()
        st.markdown(
            f"""
            <div class='receipt-hero'>
              <div style='display:flex;justify-content:space-between;align-items:center;'>
                <div>
                  <div style='font-size:0.74rem;color:#6B7280;letter-spacing:0.06em;font-weight:600;'>REIMBURSEIQ FINOPS RECEIPT</div>
                  <h3 style='margin:2px 0 0 0;color:#111827;'>AI Cost-Savings Summary</h3>
                </div>
                <span class='badge badge-approved'>SAVED {roi['cost_reduction_pct']:.1f}%</span>
              </div>
              <hr style='border:none;border-top:1px dashed #D6D5CE;margin:12px 0;'/>
              <div style='display:grid;grid-template-columns:repeat(4,1fr);gap:14px;'>
                <div>
                  <div style='font-size:0.76rem;color:#6B7280;'>Baseline Manual Cost</div>
                  <div class='mono-num' style='font-size:1.25rem;font-weight:700;color:#111827;'>₹{roi['total_manual_cost_inr']:,.2f}</div>
                  <div style='font-size:0.74rem;color:#6B7280;'>₹{roi['baseline_manual_per_claim_inr']:.0f}/claim × {roi['total_claims']}</div>
                </div>
                <div>
                  <div style='font-size:0.76rem;color:#6B7280;'>Actual AI Agent Cost</div>
                  <div class='mono-num' style='font-size:1.25rem;font-weight:700;color:#111827;'>₹{roi['total_ai_cost_inr']:,.2f}</div>
                  <div style='font-size:0.74rem;color:#6B7280;'>avg ₹{roi['avg_ai_cost_per_claim_inr']:.2f}/claim</div>
                </div>
                <div>
                  <div style='font-size:0.76rem;color:#6B7280;'>Net Money Saved</div>
                  <div class='mono-num' style='font-size:1.25rem;font-weight:700;color:#14532D;'>₹{roi['net_money_saved_inr']:,.2f}</div>
                  <div style='font-size:0.74rem;color:#166534;'>{roi['cost_reduction_pct']:.1f}% reduction</div>
                </div>
                <div>
                  <div style='font-size:0.76rem;color:#6B7280;'>Turnaround Speedup</div>
                  <div class='mono-num' style='font-size:1.25rem;font-weight:700;color:#111827;'>{roi['ai_avg_turnaround_sec']:.2f}s</div>
                  <div style='font-size:0.74rem;color:#6B7280;'>vs {roi['manual_turnaround_hours']}h manual avg</div>
                </div>
              </div>
            </div>
            <div class='receipt-perforated'></div>
            """,
            unsafe_allow_html=True,
        )

        b1, b2 = st.columns([1, 1])
        with b1:
            pdf_bytes = _build_roi_pdf(roi)
            st.download_button(
                "Export PDF Report",
                data=pdf_bytes,
                file_name="reimburseiq_roi_report.pdf",
                mime="application/pdf",
                width="stretch",
            )
        with b2:
            if st.button("Copy Summary", width="stretch"):
                st.session_state["show_copy_summary"] = True

        if st.session_state.get("show_copy_summary"):
            summary_txt = (
                f"ReimburseIQ ROI: {roi['total_claims']} claims audited | "
                f"Manual: ₹{roi['total_manual_cost_inr']:,.2f} | AI: ₹{roi['total_ai_cost_inr']:,.2f} | "
                f"Saved: ₹{roi['net_money_saved_inr']:,.2f} ({roi['cost_reduction_pct']:.1f}%) | "
                f"Turnaround: 48h -> {roi['ai_avg_turnaround_sec']:.2f}s"
            )
            st.code(summary_txt, language="text")

    # --- Tab 2: Human-in-the-Loop Review Queue --------------------------------
    with tab_queue:
        st.markdown("#### Human-in-the-Loop Review Queue")
        flagged_claims = fetch_claims(only_review=True)
        if not flagged_claims:
            st.success("All claims are verified — zero items in the Human Review Queue.")
        else:
            for fc in flagged_claims:
                ext = fc["extracted_data"]
                aud = fc["audit_result"]
                with st.container():
                    st.markdown(
                        f"""
                        <div class='fintech-card'>
                          <div style='display:flex;justify-content:space-between;'>
                            <strong class='mono-num' style='color:#111827;'>{fc['claim_id']} · {ext.get('merchant_name') or 'Unknown'} · ₹{ext['total_amount']:,.2f}</strong>
                            {_status_badge(aud['status'])}
                          </div>
                          <div style='margin-top:6px;font-size:0.84rem;color:#374151;'>
                            <strong>Math Verified:</strong> {ext['math_verified']} |
                            <strong>GSTIN:</strong> <code>{ext.get('gstin') or 'MISSING'}</code> |
                            <strong>Confidence:</strong> {aud['confidence_score']*100:.0f}%
                          </div>
                          <div style='margin-top:4px;font-size:0.84rem;color:#6B7280;'>{aud['audit_reasoning']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    a1, a2, a3, a4 = st.columns([1.1, 1.1, 1.1, 1.3])
                    max_adj = float(max(ext["total_amount"], aud["approved_amount"], 1.0))
                    init_adj = float(min(max_adj, max(0.0, aud["approved_amount"] or ext["total_amount"])))
                    adj_val = a4.number_input(
                        "Adjusted ₹",
                        min_value=0.0,
                        max_value=max_adj,
                        value=init_adj,
                        key=f"adj_{fc['claim_id']}",
                        label_visibility="collapsed",
                    )
                    if a1.button("Override & Approve", key=f"ov_{fc['claim_id']}", width="stretch"):
                        review_claim_api(fc["claim_id"], {"action": "approve_override", "reviewer_notes": "Finance override"})
                        st.rerun()
                    if a2.button("Adjust Amount", key=f"ad_{fc['claim_id']}", width="stretch"):
                        review_claim_api(
                            fc["claim_id"],
                            {"action": "adjust_amount", "adjusted_amount": adj_val, "reviewer_notes": "Adjusted by Finance"},
                        )
                        st.rerun()
                    if a3.button("Request Clarification", key=f"cl_{fc['claim_id']}", width="stretch"):
                        review_claim_api(
                            fc["claim_id"],
                            {"action": "request_clarification", "reviewer_notes": "Please submit GST tax invoice."},
                        )
                        st.rerun()

    # --- Tab 3: Live No-Code Policy Rule Configurator -------------------------
    with tab_policy:
        st.markdown("#### Live No-Code Policy Rule Configurator (L1–L5)")
        pol = fetch_policy()

        p_top1, p_top2, p_top3 = st.columns(3)
        with p_top1:
            max_age = st.number_input("Receipt Max Age (Days)", 7, 180, int(pol["max_age_days"]), step=5)
        with p_top2:
            strict_gst = st.toggle("Strict GSTIN Check (> ₹2,500)", value=bool(pol["strict_gst_check"]))
            gst_thresh = st.number_input("GSTIN Required Above (₹)", 500.0, 20000.0, float(pol["gst_required_threshold_inr"]), step=500.0)
        with p_top3:
            conf_pct = st.slider("AI Auto-Approval Confidence Threshold (%)", 70, 99, int(round(pol["confidence_threshold"] * 100)))

        st.markdown("**L1–L5 Accommodation & Daily Allowance Caps (INR)**")
        levels = ["L1", "L2", "L3", "L4", "L5"]
        c_m_h, c_nm_h, c_m_d, c_nm_d = st.columns(4)
        new_metro_h, new_nm_h, new_metro_d, new_nm_d = {}, {}, {}, {}
        for lv in levels:
            new_metro_h[lv] = float(
                c_m_h.number_input(f"{lv} Metro Hotel", 500.0, 50000.0, float(pol["metro_accommodation_caps"][lv]), step=500.0, key=f"mh_{lv}")
            )
            new_nm_h[lv] = float(
                c_nm_h.number_input(f"{lv} Non-Metro Hotel", 500.0, 50000.0, float(pol["non_metro_accommodation_caps"][lv]), step=500.0, key=f"nmh_{lv}")
            )
            new_metro_d[lv] = float(
                c_m_d.number_input(f"{lv} Metro DA", 100.0, 20000.0, float(pol["metro_da_caps"][lv]), step=100.0, key=f"md_{lv}")
            )
            new_nm_d[lv] = float(
                c_nm_d.number_input(f"{lv} Non-Metro DA", 100.0, 20000.0, float(pol["non_metro_da_caps"][lv]), step=100.0, key=f"nmd_{lv}")
            )

        if st.button("Save & Re-Run Audit", type="primary"):
            new_cfg = dict(pol)
            new_cfg.update(
                {
                    "max_age_days": int(max_age),
                    "metro_accommodation_caps": new_metro_h,
                    "non_metro_accommodation_caps": new_nm_h,
                    "metro_da_caps": new_metro_d,
                    "non_metro_da_caps": new_nm_d,
                    "gst_required_threshold_inr": float(gst_thresh),
                    "strict_gst_check": bool(strict_gst),
                    "confidence_threshold": round(conf_pct / 100.0, 2),
                }
            )
            res = save_and_rerun_policy(new_cfg)
            st.success(f"Re-evaluated {res['re_evaluated']} claims. Status changes: {res['status_changes'] or 'None'}")

    # --- Tab 4: Interactive Enterprise Scale Simulator ------------------------
    with tab_sim:
        st.markdown("#### Enterprise Scale Simulator")
        s1, s2 = st.columns(2)
        monthly_claims = s1.slider("Monthly Claim Volume", 100, 10000, 2500, step=100)
        team_size = s2.slider("Manual Finance Audit Team Size (FTEs)", 1, 50, 6)

        annual_claims = monthly_claims * 12
        manual_per_claim = float(fetch_policy()["baseline_manual_cost_inr"])
        fte_annual_cost = team_size * 600000.0
        annual_manual = annual_claims * manual_per_claim + fte_annual_cost
        annual_ai = annual_claims * 2.40

        m1, m2, m3 = st.columns(3)
        m1.metric("Projected Annual Manual Spend", f"₹{annual_manual:,.0f}")
        m2.metric("Projected Annual AI Spend", f"₹{annual_ai:,.0f}")
        m3.metric("Projected Annual Net Savings", f"₹{annual_manual - annual_ai:,.0f}")

        sim_df = pd.DataFrame(
            {
                "Execution Model": ["Manual + FTEs", "ReimburseIQ AI"],
                "Annual Spend (INR)": [annual_manual, annual_ai],
            }
        ).set_index("Execution Model")
        st.bar_chart(sim_df, color="#14532D")

    # --- Tab 5: Employee Management (HR Only, Server-Side Enforced) ---------
    with tab_hr_emp:
        st.markdown("#### Employee Management (HR Only)")
        st.caption("View and edit company-assigned employee labels and levels. Every edit is logged server-side.")
        emps = fetch_hr_employees("HR_ADMIN")
        if emps:
            emp_opts = [f"{e['employee_id']} · {e['employee_name']} ({e['employee_level']})" for e in emps]
            sel_emp_str = st.selectbox("Select Employee", emp_opts, key="hr_emp_select")
            sel_emp_id = sel_emp_str.split(" · ")[0]
            sel_emp = next(e for e in emps if e["employee_id"] == sel_emp_id)

            hc1, hc2, hc3 = st.columns([1.8, 1.0, 1.0])
            new_lbl = hc1.text_input("Employee Label", value=sel_emp["employee_label"], key=f"hr_lbl_{sel_emp_id}")
            lv_choices = ["L1", "L2", "L3", "L4", "L5"]
            new_lv = hc2.selectbox(
                "Employee Level",
                lv_choices,
                index=lv_choices.index(sel_emp["employee_level"]) if sel_emp["employee_level"] in lv_choices else 3,
                key=f"hr_lv_{sel_emp_id}",
            )
            if hc3.button("Save Employee Changes", type="primary", width="stretch", key=f"hr_save_{sel_emp_id}"):
                update_hr_employee(sel_emp_id, new_lbl, new_lv, st.session_state.user_id or "HR-ADMIN-01", "HR_ADMIN")
                st.success(f"Updated {sel_emp_id} and recorded audit log entry.")
                st.rerun()

            st.markdown("**Employee Directory**")
            st.dataframe(pd.DataFrame(emps), width="stretch", hide_index=True)

        edit_logs = fetch_hr_employee_edits("HR_ADMIN")
        st.markdown("**HR Edit Audit Log**")
        if edit_logs:
            st.dataframe(pd.DataFrame(edit_logs), width="stretch", hide_index=True)
        else:
            st.info("No employee profile edits logged yet.")

# ==============================================================================
# BOTTOM OF PAGE: NET AI SAVING SUMMARY (#6)
# ==============================================================================
st.markdown("<div style='margin-top:18px;'></div>", unsafe_allow_html=True)
st.markdown(
    f"""
    <div class='fintech-card' style='background:#12261E;border-color:#1E3A2F;color:#FFFFFF;'>
      <div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;'>
        <div>
          <div style='font-size:0.72rem;color:#86EFAC;font-weight:700;letter-spacing:0.06em;'>NET AI SAVING</div>
          <div class='mono-num' style='font-size:1.35rem;font-weight:800;color:#FFFFFF;margin-top:2px;'>
            ₹{roi_summary['net_money_saved_inr']:,.2f} saved
          </div>
          <div style='font-size:0.80rem;color:#D1D5DB;'>
            {roi_summary['cost_reduction_pct']:.1f}% vs ₹{roi_summary['baseline_manual_per_claim_inr']:.0f}/claim manual
          </div>
        </div>
        <div style='display:flex;gap:24px;flex-wrap:wrap;'>
          <div>
            <div style='font-size:0.70rem;color:#9CA3AF;'>Total Manual Baseline</div>
            <div class='mono-num' style='font-size:1.0rem;font-weight:700;color:#F9FAFB;'>₹{roi_summary['total_manual_cost_inr']:,.2f}</div>
          </div>
          <div>
            <div style='font-size:0.70rem;color:#9CA3AF;'>Total AI Audit Cost</div>
            <div class='mono-num' style='font-size:1.0rem;font-weight:700;color:#86EFAC;'>₹{roi_summary['total_ai_cost_inr']:,.2f}</div>
          </div>
          <div>
            <div style='font-size:0.70rem;color:#9CA3AF;'>Claims Audited</div>
            <div class='mono-num' style='font-size:1.0rem;font-weight:700;color:#F9FAFB;'>{roi_summary['total_claims']}</div>
          </div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
