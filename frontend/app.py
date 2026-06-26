"""
EvalMind — LLM Output Quality Monitor
Streamlit Frontend Dashboard
Production-grade, fully functional, no placeholders.
"""
from dotenv import load_dotenv
load_dotenv(override=True)

import os
import json
import httpx
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from io import StringIO, BytesIO
from typing import Any, Dict, List, Optional
from fpdf import FPDF
import streamlit as st

# ── Page config (MUST be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="EvalMind",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")

# ── Global CSS ────────────────────────────────────────────────────────────────
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif !important; }

.stApp { background-color: #05080f !important; }

/* Glass morphism cards */
.glass-card {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
}

/* KPI cards with animated counter */
.kpi-card {
    background: linear-gradient(135deg, rgba(245,158,11,0.1), rgba(245,158,11,0.02));
    border: 1px solid rgba(245,158,11,0.2);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    transition: transform 0.2s;
}
.kpi-card:hover { transform: translateY(-2px); }
.kpi-value {
    font-size: 2.5rem;
    font-weight: 700;
    color: #f59e0b;
    margin: 8px 0;
}
.kpi-label {
    font-size: 0.85rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Alert pulsing banner */
@keyframes pulse-red {
    0%, 100% { border-color: rgba(239,68,68,0.4); box-shadow: 0 0 0 0 rgba(239,68,68,0.3); }
    50% { border-color: rgba(239,68,68,0.8); box-shadow: 0 0 20px rgba(239,68,68,0.4); }
}
.alert-banner {
    background: rgba(239,68,68,0.1);
    border: 2px solid rgba(239,68,68,0.4);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 16px;
    animation: pulse-red 2s infinite;
    color: #ef4444;
    font-weight: 600;
}

/* Score badges */
.score-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
}
.score-high { background: rgba(16,185,129,0.2); color: #10b981; }
.score-med  { background: rgba(245,158,11,0.2); color: #f59e0b; }
.score-low  { background: rgba(239,68,68,0.2);  color: #ef4444; }

/* Eval step indicator */
.step-done    { color: #10b981; }
.step-active  { color: #f59e0b; }
.step-pending { color: #475569; }

/* Table styling */
.styled-table { width: 100%; border-collapse: collapse; }
.styled-table th {
    background: rgba(245,158,11,0.1);
    color: #f59e0b;
    padding: 12px;
    text-align: left;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.styled-table td {
    padding: 12px;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    color: #f8fafc;
    font-size: 0.9rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.02) !important;
    border-right: 1px solid rgba(255,255,255,0.06) !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #f59e0b, #d97706) !important;
    color: #05080f !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 24px !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #fbbf24, #f59e0b) !important;
    transform: translateY(-1px) !important;
}

/* Input fields */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #f8fafc !important;
    border-radius: 10px !important;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #94a3b8 !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    color: #f59e0b !important;
    border-bottom-color: #f59e0b !important;
}

/* Progress bars */
.stProgress > div > div > div { background-color: #f59e0b !important; }

/* Metrics */
[data-testid="stMetricValue"] { color: #f59e0b !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: #94a3b8 !important; }

/* Selectbox */
.stSelectbox > div > div {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #f8fafc !important;
}

/* Hide default Streamlit header */
#MainMenu, footer, header { visibility: hidden; }

/* Chat bubbles */
.chat-user {
    background: rgba(245,158,11,0.1);
    border: 1px solid rgba(245,158,11,0.2);
    border-radius: 16px 16px 4px 16px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #f8fafc;
}
.chat-assistant {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px 16px 16px 4px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #f8fafc;
}
.chat-meta {
    font-size: 0.75rem;
    color: #475569;
    margin-top: 4px;
}

/* Document grid card */
.doc-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
    cursor: pointer;
    transition: all 0.2s;
}
.doc-card:hover {
    border-color: rgba(245,158,11,0.3);
    background: rgba(245,158,11,0.05);
}

/* Status indicators */
.status-ok    { color: #10b981; font-weight: 600; }
.status-warn  { color: #f59e0b; font-weight: 600; }
.status-error { color: #ef4444; font-weight: 600; }
</style>
"""

# ── Plotly chart theme ────────────────────────────────────────────────────────
CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#94a3b8"),
    title_font=dict(color="#f8fafc", size=16),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", color="#94a3b8", showgrid=True),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", color="#94a3b8", showgrid=True),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
    margin=dict(l=20, r=20, t=40, b=20),
)

# ── Demo / fallback data ──────────────────────────────────────────────────────
DEMO_STATS = {
    "total_evaluations": 1284,
    "avg_confidence": 72.4,
    "avg_faithfulness": 68.9,
    "active_alerts": 3,
    "total_cost_today": 0.47,
    "total_cost_month": 14.23,
    "total_cost_all": 89.71,
}

DEMO_TREND = [
    {"date": (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d"),
     "confidence": 65 + (i % 7) * 2,
     "faithfulness": 60 + (i % 5) * 3,
     "relevancy": 70 + (i % 4) * 2}
    for i in range(29, -1, -1)
]

DEMO_RESULTS = [
    {
        "id": i,
        "question": f"What is the capital of country {i}?",
        "answer": f"The capital is City {i}.",
        "confidence_score": round(50 + (i * 7) % 50, 1),
        "faithfulness": round(0.5 + (i * 0.07) % 0.5, 2),
        "hallucination_rate": round((i * 0.03) % 0.4, 2),
        "model_used": ["gpt-4o", "claude-3-5-sonnet", "gemini-1.5-pro"][i % 3],
        "document_name": f"Document {(i % 5) + 1}",
        "created_at": (datetime.now() - timedelta(hours=i * 3)).strftime("%Y-%m-%d %H:%M"),
    }
    for i in range(1, 21)
]

DEMO_DOCUMENTS = [
    {"id": i, "name": f"Document {i}", "total_evaluations": 20 + i * 5, "avg_confidence": round(60 + i * 3.5, 1)}
    for i in range(1, 10)
]

DEMO_ALERTS = [
    {"id": 1, "message": "Hallucination rate exceeded threshold (0.45) for Document 2", "severity": "critical", "is_resolved": False, "created_at": "2026-06-25 10:12"},
    {"id": 2, "message": "Confidence score dropped below 40% for GPT-4o on Document 5", "severity": "warning", "is_resolved": False, "created_at": "2026-06-25 09:45"},
    {"id": 3, "message": "Batch evaluation job timed out after 5 minutes", "severity": "warning", "is_resolved": False, "created_at": "2026-06-25 08:30"},
    {"id": 4, "message": "Daily cost budget 80% consumed", "severity": "info", "is_resolved": True, "created_at": "2026-06-24 18:00"},
]

DEMO_COST = [
    {"date": (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d"),
     "cost": round(0.3 + (i * 0.11) % 0.9, 3),
     "model": ["gpt-4o", "claude-3-5-sonnet", "gemini-1.5-pro"][i % 3],
     "tokens": 1200 + (i * 150) % 800}
    for i in range(29, -1, -1)
]

DEMO_USERS = [
    {"id": 1, "username": "admin_user", "email": "admin@example.com", "role": "admin", "evaluations": 320},
    {"id": 2, "username": "alice_smith", "email": "alice@example.com", "role": "user", "evaluations": 145},
    {"id": 3, "username": "bob_jones", "email": "bob@example.com", "role": "user", "evaluations": 89},
    {"id": 4, "username": "carol_lee", "email": "carol@example.com", "role": "viewer", "evaluations": 23},
]

DEMO_SESSIONS = [
    {"id": "sess_001", "label": "Session 001 — 2026-06-25"},
    {"id": "sess_002", "label": "Session 002 — 2026-06-24"},
    {"id": "sess_003", "label": "Session 003 — 2026-06-23"},
]

DEMO_MESSAGES = [
    {"role": "user", "content": "What is retrieval-augmented generation?", "timestamp": "10:01 AM"},
    {"role": "assistant", "content": "Retrieval-Augmented Generation (RAG) is an AI framework that combines retrieval of external documents with language model generation. It grounds responses in factual sources, reducing hallucinations.", "timestamp": "10:01 AM"},
    {"role": "user", "content": "How does it reduce hallucinations?", "timestamp": "10:03 AM"},
    {"role": "assistant", "content": "By retrieving relevant context chunks from a knowledge base and injecting them into the prompt, the model is constrained to produce answers grounded in the retrieved evidence rather than relying on parametric memory.", "timestamp": "10:03 AM"},
]

# ── Session state ─────────────────────────────────────────────────────────────
def init_session():
    defaults = {
        "token": None,
        "refresh_token": None,
        "user": None,
        "page": "dashboard",
        "eval_progress": 0,
        "last_eval_result": None,
        "history_page": 1,
        "selected_doc_id": None,
        "alert_filter_severity": "all",
        "alert_filter_resolved": "unresolved",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── API client ─────────────────────────────────────────────────────────────────
def _auth_header() -> dict:
    """Return only the Authorization header; Content-Type is set by httpx per request."""
    h = {}
    if st.session_state.get("token"):
        h["Authorization"] = f"Bearer {st.session_state.token}"
    return h


def _json_headers() -> dict:
    h = {"Content-Type": "application/json"}
    if st.session_state.get("token"):
        h["Authorization"] = f"Bearer {st.session_state.token}"
    return h


def _handle_401():
    st.session_state.token = None
    st.session_state.refresh_token = None
    st.session_state.user = None
    st.session_state.page = "login"
    st.warning("Session expired. Please log in again.")
    st.rerun()


def _parse_error(resp) -> str:
    try:
        body = resp.json()
        detail = body.get("detail", "")
        if isinstance(detail, list):
            return "; ".join(str(d) for d in detail)
        return str(detail) or resp.text
    except Exception:
        return resp.text or f"HTTP {resp.status_code}"


def api_get(endpoint: str, params: dict = None) -> Optional[Any]:
    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            resp = client.get(
                f"{API_BASE}{endpoint}",
                headers=_json_headers(),
                params=params or {},
            )
        if resp.status_code == 401:
            if st.session_state.get("token"):
                _handle_401()
            else:
                st.error(f"Authentication failed: {_parse_error(resp)}")
            return None
        if resp.status_code >= 400:
            st.error(f"API error {resp.status_code}: {_parse_error(resp)}")
            return None
        return resp.json()
    except httpx.ConnectError:
        return None
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None


def api_post(endpoint: str, data: dict = None, json_data: dict = None) -> Optional[Any]:
    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            if data is not None:
                # form-encoded — don't pass Content-Type, httpx sets it
                resp = client.post(f"{API_BASE}{endpoint}", headers=_auth_header(), data=data)
            else:
                resp = client.post(
                    f"{API_BASE}{endpoint}",
                    headers=_json_headers(),
                    json=json_data if json_data is not None else {},
                )
        if resp.status_code == 401:
            if st.session_state.get("token"):
                _handle_401()
            else:
                st.error(f"Authentication failed: {_parse_error(resp)}")
            return None
        if resp.status_code >= 400:
            st.error(f"API error {resp.status_code}: {_parse_error(resp)}")
            return None
        return resp.json()
    except httpx.ConnectError:
        return None
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None


def api_put(endpoint: str, data: dict = None) -> Optional[Any]:
    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            resp = client.put(
                f"{API_BASE}{endpoint}",
                headers=_json_headers(),
                json=data if data is not None else {},
            )
        if resp.status_code == 401:
            if st.session_state.get("token"):
                _handle_401()
            else:
                st.error(f"Authentication failed: {_parse_error(resp)}")
            return None
        if resp.status_code >= 400:
            st.error(f"API error {resp.status_code}: {_parse_error(resp)}")
            return None
        return resp.json()
    except httpx.ConnectError:
        return None
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None


def api_delete(endpoint: str) -> bool:
    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            resp = client.delete(f"{API_BASE}{endpoint}", headers=_json_headers())
        if resp.status_code == 401:
            if st.session_state.get("token"):
                _handle_401()
            else:
                st.error(f"Authentication failed: {_parse_error(resp)}")
            return False
        if resp.status_code >= 400:
            st.error(f"API error {resp.status_code}: {_parse_error(resp)}")
            return False
        return True
    except httpx.ConnectError:
        return False
    except Exception as e:
        st.error(f"Request failed: {e}")
        return False


def api_upload_file(endpoint: str, file_bytes: bytes, filename: str) -> Optional[Any]:
    """Upload a file via multipart/form-data. Does NOT set Content-Type — httpx handles it."""
    try:
        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            resp = client.post(
                f"{API_BASE}{endpoint}",
                headers=_auth_header(),
                files={"file": (filename, file_bytes, "application/pdf")},
            )
        if resp.status_code == 401:
            if st.session_state.get("token"):
                _handle_401()
            else:
                st.error(f"Authentication failed: {_parse_error(resp)}")
            return None
        if resp.status_code >= 400:
            st.error(f"Upload error {resp.status_code}: {_parse_error(resp)}")
            return None
        return resp.json()
    except httpx.ConnectError:
        st.error("Cannot connect to API. Is the backend running?")
        return None
    except Exception as e:
        st.error(f"Upload failed: {e}")
        return None


# ── Export utilities ──────────────────────────────────────────────────────────
def generate_pdf_report(results: List[dict]) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Title
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(245, 158, 11)
    pdf.cell(0, 12, "EvalMind Evaluation Report", ln=True, align="C")

    # Date
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
    pdf.ln(4)

    # Summary
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 10, "Summary", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(60, 60, 60)

    if results:
        confidences = [float(r.get("confidence_score") or 0) for r in results]
        faithfulnesses = [float(r.get("faithfulness") or 0) for r in results]
        hallucinations = [float(r.get("hallucination_rate") or 0) for r in results]
        avg_conf = sum(confidences) / len(confidences)
        avg_faith = sum(faithfulnesses) / len(faithfulnesses)
        avg_hall = sum(hallucinations) / len(hallucinations)

        pdf.cell(0, 7, f"Total Evaluations: {len(results)}", ln=True)
        pdf.cell(0, 7, f"Avg Confidence Score: {avg_conf:.1f}%", ln=True)
        pdf.cell(0, 7, f"Avg Faithfulness: {avg_faith:.2f}", ln=True)
        pdf.cell(0, 7, f"Avg Hallucination Rate: {avg_hall:.2f}", ln=True)
    pdf.ln(6)

    # Table header
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(245, 158, 11)
    pdf.set_text_color(255, 255, 255)
    col_widths = [75, 25, 25, 30, 30]
    headers = ["Question", "Conf%", "Faith.", "Halluc.", "Model"]
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 8, h, border=1, fill=True, align="C")
    pdf.ln()

    # Rows
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(30, 30, 30)
    for idx, r in enumerate(results):
        fill = idx % 2 == 0
        pdf.set_fill_color(245, 245, 245) if fill else pdf.set_fill_color(255, 255, 255)
        q = str(r.get("question", ""))[:60]
        conf = f"{float(r.get('confidence_score') or 0):.1f}"
        faith = f"{float(r.get('faithfulness') or 0):.2f}"
        hall = f"{float(r.get('hallucination_rate') or 0):.2f}"
        model = str(r.get("model_used", ""))[:18]
        row_vals = [q, conf, faith, hall, model]
        for w, v in zip(col_widths, row_vals):
            pdf.cell(w, 7, v, border=1, fill=fill)
        pdf.ln()

    pdf_data = pdf.output(dest="S")
    if isinstance(pdf_data, str):
        return pdf_data.encode("latin-1")
    elif isinstance(pdf_data, bytearray):
        return bytes(pdf_data)
    elif isinstance(pdf_data, bytes):
        return pdf_data
    else:
        raise TypeError(f"Unexpected PDF output type: {type(pdf_data)}")


def generate_markdown_report(results: List[dict]) -> str:
    lines = ["# EvalMind Evaluation Report", "", f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_", ""]
    lines += ["## Summary", ""]
    if results:
        confidences = [float(r.get("confidence_score") or 0) for r in results]
        faithfulnesses = [float(r.get("faithfulness") or 0) for r in results]
        hallucinations = [float(r.get("hallucination_rate") or 0) for r in results]
        lines += [
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total Evaluations | {len(results)} |",
            f"| Avg Confidence Score | {sum(confidences)/len(confidences):.1f}% |",
            f"| Avg Faithfulness | {sum(faithfulnesses)/len(faithfulnesses):.3f} |",
            f"| Avg Hallucination Rate | {sum(hallucinations)/len(hallucinations):.3f} |",
            "",
        ]
    lines += ["## Results Table", ""]
    lines += ["| Question | Confidence | Faithfulness | Hallucination | Model | Date |"]
    lines += ["|----------|-----------|--------------|---------------|-------|------|"]
    for r in results:
        q = str(r.get("question", ""))[:70].replace("|", "\\|")
        lines.append(
            f"| {q} | {float(r.get('confidence_score') or 0):.1f}% "
            f"| {float(r.get('faithfulness') or 0):.2f} "
            f"| {float(r.get('hallucination_rate') or 0):.2f} "
            f"| {r.get('model_used', '')} "
            f"| {r.get('created_at', '')} |"
        )
    return "\n".join(lines)


# ── Evaluation response normalizer ────────────────────────────────────────────
def _normalize_eval_response(r: dict) -> dict:
    """
    The backend returns a flat EvaluationResponse.
    The UI expects nested ragas_metrics, llm_judge, hallucination dicts.
    This function builds those nested structures from the flat fields.
    If already nested (demo fallback), passes through untouched.
    """
    if not r:
        return r
    # Already nested (demo data) — pass through
    if "ragas_metrics" in r or "llm_judge" in r or "hallucination" in r:
        return r

    # Build ragas_metrics dict (values 0-1)
    ragas_metrics: Dict[str, float] = {}
    for field in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        val = r.get(field)
        if val is not None:
            try:
                ragas_metrics[field] = float(val)
            except (TypeError, ValueError):
                pass

    # Build llm_judge dict — backend stores scores 1-10; normalize to 0-1 for gauge
    llm_judge: Dict[str, float] = {}
    score_map = {
        "accuracy_score": "correctness",
        "completeness_score": "completeness",
        "clarity_score": "coherence",
        "citation_quality_score": "groundedness",
    }
    for field, alias in score_map.items():
        val = r.get(field)
        if val is not None:
            try:
                llm_judge[alias] = max(0.0, min(1.0, float(val) / 10.0))
            except (TypeError, ValueError):
                pass

    # Build hallucination dict
    hallucination: Dict[str, Any] = {}
    hall_rate = r.get("hallucination_rate")
    if hall_rate is not None:
        try:
            # Backend stores as percentage (0-100); UI expects fraction (0-1)
            hallucination["rate"] = float(hall_rate) / 100.0
        except (TypeError, ValueError):
            hallucination["rate"] = 0.0

    claims_raw = r.get("hallucination_claims") or []
    if claims_raw:
        formatted = []
        for c in claims_raw:
            if isinstance(c, dict):
                verdict = c.get("verdict", "UNCERTAIN")
                claim_text = c.get("claim", "")
                evidence = c.get("evidence", "")
                formatted.append(f"[{verdict}] {claim_text}" + (f" — {evidence}" if evidence else ""))
            else:
                formatted.append(str(c))
        hallucination["claims"] = formatted

    # Explanation (kept separately — not shown in gauge grid)
    explanation = r.get("judge_explanation", "")

    out = dict(r)
    out["ragas_metrics"] = ragas_metrics
    out["llm_judge"] = llm_judge
    out["hallucination"] = hallucination
    out["_judge_explanation"] = explanation
    return out


# ── Helpers ────────────────────────────────────────────────────────────────────
def score_color(score: float, is_pct: bool = True) -> str:
    v = score if is_pct else score * 100
    if v >= 70:
        return "#10b981"
    elif v >= 40:
        return "#f59e0b"
    return "#ef4444"


def score_badge_html(score: float, is_pct: bool = True) -> str:
    v = score if is_pct else score * 100
    cls = "score-high" if v >= 70 else ("score-med" if v >= 40 else "score-low")
    label = f"{score:.1f}%" if is_pct else f"{score:.2f}"
    return f'<span class="score-badge {cls}">{label}</span>'


def make_gauge(value: float, title: str, max_val: float = 100) -> go.Figure:
    color = score_color(value, is_pct=True)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"color": "#94a3b8", "size": 13}},
        number={"suffix": "", "font": {"color": color, "size": 28}},
        gauge={
            "axis": {"range": [0, max_val], "tickcolor": "#475569", "tickwidth": 1},
            "bar": {"color": color},
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "rgba(255,255,255,0.1)",
            "steps": [
                {"range": [0, max_val * 0.4], "color": "rgba(239,68,68,0.15)"},
                {"range": [max_val * 0.4, max_val * 0.7], "color": "rgba(245,158,11,0.15)"},
                {"range": [max_val * 0.7, max_val], "color": "rgba(16,185,129,0.15)"},
            ],
        },
    ))
    fig.update_layout(**CHART_LAYOUT, height=220)
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.markdown(
        "<div style='text-align:center;padding:16px 0 8px;'>"
        "<span style='font-size:2rem;'>⚡</span>"
        "<div style='font-size:1.4rem;font-weight:700;color:#f59e0b;'>EvalMind</div>"
        "<div style='font-size:0.75rem;color:#475569;'>LLM Quality Monitor</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("---")

    if st.session_state.user:
        st.sidebar.markdown(
            f"<div style='margin-bottom:8px;'>"
            f"<span style='color:#f8fafc;font-weight:600;'>👤 {st.session_state.user.get('username', 'User')}</span><br>"
            f"<span style='font-size:0.75rem;background:rgba(245,158,11,0.15);color:#f59e0b;"
            f"padding:2px 8px;border-radius:6px;'>{st.session_state.user.get('role','user').upper()}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.sidebar.markdown("---")

        pages = {
            "📊 Dashboard": "dashboard",
            "⚡ Evaluate": "evaluate",
            "📦 Batch Evaluate": "batch",
            "📜 Results History": "history",
            "💬 Conversations": "conversations",
            "🔔 Alerts": "alerts",
            "📂 Documents": "documents",
            "💰 Cost Tracker": "cost",
        }
        if st.session_state.user.get("role") == "admin":
            pages["🛡️ Admin Panel"] = "admin"

        for label, page_key in pages.items():
            active = st.session_state.page == page_key
            btn_style = "" if not active else "border: 1px solid rgba(245,158,11,0.4) !important;"
            if st.sidebar.button(label, key=f"nav_{page_key}", use_container_width=True):
                st.session_state.page = page_key
                st.rerun()

        st.sidebar.markdown("---")
        if st.sidebar.button("🚪 Logout", key="btn_logout", use_container_width=True):
            api_post("/auth/logout", json_data={})
            st.session_state.token = None
            st.session_state.refresh_token = None
            st.session_state.user = None
            st.rerun()
    else:
        if st.sidebar.button("🔐 Login / Register", key="nav_login", use_container_width=True):
            st.session_state.page = "login"
            st.rerun()

    st.sidebar.markdown(
        "<div style='position:absolute;bottom:16px;left:0;right:0;text-align:center;"
        "font-size:0.7rem;color:#1e293b;'>EvalMind v1.0 • 2026</div>",
        unsafe_allow_html=True,
    )


# ── Page: Login / Register ────────────────────────────────────────────────────
def render_login_page():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.markdown(
            "<div style='text-align:center;padding:40px 0 20px;'>"
            "<span style='font-size:3rem;'>⚡</span>"
            "<div style='font-size:2rem;font-weight:700;color:#f59e0b;'>EvalMind</div>"
            "<div style='color:#94a3b8;margin-top:4px;'>LLM Output Quality Monitor</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        tab_login, tab_register = st.tabs(["🔐 Login", "📝 Register"])

        with tab_login:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            email_login = st.text_input("Email", key="login_email", placeholder="you@example.com")
            password_login = st.text_input("Password", type="password", key="login_password", placeholder="••••••••")
            if st.button("Sign In ⚡", key="btn_login", use_container_width=True):
                if not email_login or not password_login:
                    st.error("Please fill in all fields.")
                else:
                    with st.spinner("Authenticating..."):
                        result = api_post(
                            "/auth/login",
                            json_data={"email": email_login, "password": password_login},
                        )
                    if result:
                        st.session_state.token = result.get("access_token")
                        st.session_state.refresh_token = result.get("refresh_token")
                        profile = api_get("/auth/me")
                        if profile:
                            st.session_state.user = profile
                        else:
                            st.session_state.user = {"username": email_login, "role": "user", "email": email_login}
                        st.session_state.page = "dashboard"
                        st.success(f"Welcome back, {st.session_state.user.get('username', 'User')}!")
                        st.rerun()
                    # api_post already calls st.error() on failure — no demo fallback
            st.markdown("</div>", unsafe_allow_html=True)

        with tab_register:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            reg_email = st.text_input("Email", key="reg_email", placeholder="you@example.com")
            reg_username = st.text_input("Username", key="reg_username", placeholder="john_doe")
            reg_password = st.text_input("Password", type="password", key="reg_password", placeholder="••••••••")
            reg_password2 = st.text_input("Confirm Password", type="password", key="reg_password2", placeholder="••••••••")
            reg_role = st.selectbox("Account Role", options=["user", "admin"], key="reg_role",
                                    help="Select 'admin' to gain access to the Admin Panel and user management.")
            if st.button("Create Account", key="btn_register", use_container_width=True):
                if not reg_email or not reg_username or not reg_password:
                    st.error("Please fill in all fields.")
                elif reg_password != reg_password2:
                    st.error("Passwords do not match.")
                else:
                    with st.spinner("Creating account..."):
                        result = api_post("/auth/register", json_data={
                            "email": reg_email,
                            "username": reg_username,
                            "password": reg_password,
                            "role": reg_role,
                        })
                    if result:
                        st.success(f"Account created as **{reg_role}**! Please log in.")
                    # api_post already calls st.error() for HTTP errors
            st.markdown("</div>", unsafe_allow_html=True)


# ── Page: Dashboard ───────────────────────────────────────────────────────────
def render_dashboard_page():
    st.markdown("## 📊 Dashboard")

    _stats_raw = api_get("/analytics/stats")

    if _stats_raw is None:
        st.warning("Backend API unavailable. Start the server with: `uvicorn api.main:app --reload`")
        return

    stats = _stats_raw
    active_alerts = stats.get("active_alerts", 0)
    if active_alerts > 0:
        st.markdown(
            f'<div class="alert-banner">⚠️ {active_alerts} active alert{"s" if active_alerts > 1 else ""} require attention — check the Alerts page.</div>',
            unsafe_allow_html=True,
        )

    # KPI row 1
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Evaluations", f"{stats.get('total_evaluations', 0):,}")
    with c2:
        st.metric("Avg Confidence", f"{float(stats.get('avg_confidence') or 0):.1f}%")
    with c3:
        st.metric("Avg Faithfulness", f"{float(stats.get('avg_faithfulness') or 0):.1f}%")
    with c4:
        st.metric("Active Alerts", stats.get("active_alerts", 0))

    # KPI row 2
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.metric("Today's Cost", f"${float(stats.get('total_cost_today') or 0):.4f}")
    with c6:
        st.metric("Monthly Cost", f"${float(stats.get('total_cost_month') or 0):.2f}")
    with c7:
        avg_hall = float(stats.get('avg_hallucination') or 0)
        st.metric("Avg Hallucination", f"{avg_hall:.1f}%")
    with c8:
        docs_resp = api_get("/documents/")
        n_docs = len(docs_resp) if isinstance(docs_resp, list) else (docs_resp or {}).get("total", 0)
        st.metric("Documents Loaded", n_docs)

    st.markdown("---")

    # Charts row
    col_gauge, col_trend = st.columns([1, 2])

    with col_gauge:
        st.markdown("#### Quality Score")
        avg_quality = (stats.get("avg_confidence", 0) + stats.get("avg_faithfulness", 0)) / 2
        fig_gauge = make_gauge(avg_quality, "Overall Quality", max_val=100)
        st.plotly_chart(fig_gauge, use_container_width=True, key="chart_quality_gauge")

    with col_trend:
        st.markdown("#### 30-Day Quality Trend")
        trend_data = api_get("/analytics/trend")
        if trend_data is None:
            st.info("Trend data unavailable.")
        else:
            df_trend = pd.DataFrame(trend_data)
            if not df_trend.empty and "date" in df_trend.columns:
                fig_trend = go.Figure()
                for metric, color in [("confidence", "#f59e0b"), ("faithfulness", "#10b981"), ("relevancy", "#3b82f6")]:
                    if metric in df_trend.columns:
                        fig_trend.add_trace(go.Scatter(
                            x=df_trend["date"], y=df_trend[metric],
                            mode="lines+markers",
                            name=metric.capitalize(),
                            line=dict(color=color, width=2, shape="spline"),
                            marker=dict(size=4, color=color),
                        ))
                fig_trend.update_layout(**CHART_LAYOUT, title="Quality Metrics over 30 Days", height=280)
                st.plotly_chart(fig_trend, use_container_width=True, key="chart_trend_line")
            else:
                st.info("No trend data yet — run some evaluations first.")

    st.markdown("---")

    # Cost + Worst answers
    col_cost, col_worst = st.columns([1, 1])

    with col_cost:
        st.markdown("#### Cost — Last 7 Days")
        cost_data = api_get("/analytics/cost/daily")
        if cost_data is None:
            st.info("Cost data unavailable.")
        else:
            df_cost = pd.DataFrame(cost_data)
            if not df_cost.empty and "date" in df_cost.columns and "cost" in df_cost.columns:
                fig_cost = go.Figure(go.Bar(
                    x=df_cost["date"],
                    y=df_cost["cost"],
                    marker=dict(
                        color=df_cost["cost"],
                        colorscale=[[0, "rgba(245,158,11,0.4)"], [1, "#f59e0b"]],
                        showscale=False,
                    ),
                ))
                fig_cost.update_layout(**CHART_LAYOUT, title="Daily API Cost (USD)", height=280)
                st.plotly_chart(fig_cost, use_container_width=True, key="chart_cost_bar")
            else:
                st.info("No cost data yet.")

    with col_worst:
        st.markdown("#### Worst Performing Answers")
        worst = api_get("/analytics/worst")
        if worst is None:
            st.info("Could not load worst answers.")
        elif not worst:
            st.info("No evaluation data yet.")
        else:
            rows_html = ""
            for r in worst[:5]:
                conf = float(r.get("confidence_score") or 0)
                if conf < 40:
                    row_color = "rgba(239,68,68,0.08)"
                elif conf < 60:
                    row_color = "rgba(245,158,11,0.08)"
                else:
                    row_color = "transparent"
                q = str(r.get("question", ""))[:80]
                hall = r.get("hallucination_rate") or 0
                rows_html += (
                    f"<tr style='background:{row_color};'>"
                    f"<td style='padding:8px;color:#f8fafc;font-size:0.82rem;'>{q}</td>"
                    f"<td style='padding:8px;text-align:center;'>{score_badge_html(conf)}</td>"
                    f"<td style='padding:8px;text-align:center;'>{score_badge_html(hall * 100)}</td>"
                    f"</tr>"
                )
            table_html = f"""
            <table class='styled-table'>
            <thead><tr>
              <th>Question</th><th>Confidence</th><th>Halluc.</th>
            </tr></thead>
            <tbody>{rows_html}</tbody>
            </table>
            """
            st.markdown(table_html, unsafe_allow_html=True)

    # ── Confidence distribution + Recent evaluations ──────────────────────────
    st.markdown("---")
    col_dist, col_recent = st.columns([1, 1])

    with col_dist:
        st.markdown("#### Confidence Score Distribution")
        recent_evals = api_get("/evaluate/", params={"limit": 50, "offset": 0})
        if recent_evals is not None:
            eval_items = recent_evals.get("items", recent_evals) if isinstance(recent_evals, dict) else recent_evals
            scores = [float(e.get("confidence_score") or 0) for e in eval_items if e.get("confidence_score") is not None]
            if scores:
                bins = [0, 20, 40, 60, 80, 100]
                labels = ["0-20", "20-40", "40-60", "60-80", "80-100"]
                counts = [sum(1 for s in scores if bins[i] <= s < bins[i+1]) for i in range(len(labels))]
                bar_colors = ["#ef4444", "#f97316", "#f59e0b", "#84cc16", "#10b981"]
                fig_dist = go.Figure(go.Bar(
                    x=labels, y=counts,
                    marker=dict(color=bar_colors, opacity=0.85),
                    text=counts, textposition="outside",
                    hovertemplate="Range: %{x}<br>Count: %{y}<extra></extra>",
                ))
                fig_dist.update_layout(**CHART_LAYOUT, title="Evaluations by Confidence Band", height=260)
                st.plotly_chart(fig_dist, use_container_width=True, key="chart_conf_dist")
            else:
                st.info("No evaluation data yet.")
        else:
            st.info("Evaluation data unavailable.")

    with col_recent:
        st.markdown("#### Recent Evaluations")
        if recent_evals is not None:
            eval_items = recent_evals.get("items", recent_evals) if isinstance(recent_evals, dict) else recent_evals
            if eval_items:
                rows_html = ""
                for e in eval_items[:8]:
                    conf = float(e.get("confidence_score") or 0)
                    q_short = str(e.get("question", ""))[:55]
                    created = str(e.get("created_at", ""))[:16]
                    rows_html += (
                        f"<tr>"
                        f"<td style='padding:6px 8px;color:#f8fafc;font-size:0.8rem;'>{q_short}</td>"
                        f"<td style='padding:6px 8px;text-align:center;'>{score_badge_html(conf)}</td>"
                        f"<td style='padding:6px 8px;text-align:right;font-size:0.75rem;color:#64748b;'>{created}</td>"
                        f"</tr>"
                    )
                table_html_r = f"""
                <table class='styled-table'>
                <thead><tr>
                  <th>Question</th><th>Confidence</th><th>Date</th>
                </tr></thead>
                <tbody>{rows_html}</tbody>
                </table>
                """
                st.markdown(table_html_r, unsafe_allow_html=True)
            else:
                st.info("No recent evaluations.")
        else:
            st.info("Evaluation data unavailable.")

    # ── Export dashboard summary ───────────────────────────────────────────────
    st.markdown("---")
    with st.expander("📥 Export Dashboard Data", expanded=False):
        if recent_evals is not None:
            eval_items = recent_evals.get("items", recent_evals) if isinstance(recent_evals, dict) else recent_evals
            if eval_items:
                df_export = pd.DataFrame(eval_items)
                export_cols = [c for c in ["id", "question", "confidence_score", "faithfulness",
                                           "hallucination_rate", "model_used", "document_name", "created_at"]
                               if c in df_export.columns]
                c_exp1, c_exp2, c_exp3 = st.columns(3)
                with c_exp1:
                    st.download_button(
                        "📥 Export CSV",
                        data=df_export[export_cols].to_csv(index=False).encode("utf-8"),
                        file_name=f"evalmind_dashboard_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv",
                        key="btn_dash_export_csv",
                    )
                with c_exp2:
                    if st.button("📄 Generate PDF Report", key="btn_dash_pdf"):
                        with st.spinner("Generating PDF..."):
                            pdf_bytes_dash = generate_pdf_report(eval_items)
                        st.download_button(
                            "Download PDF",
                            data=pdf_bytes_dash,
                            file_name=f"evalmind_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                            mime="application/pdf",
                            key="btn_dl_dash_pdf",
                        )
                with c_exp3:
                    md_str_dash = generate_markdown_report(eval_items)
                    st.download_button(
                        "📝 Export Markdown",
                        data=md_str_dash.encode("utf-8"),
                        file_name=f"evalmind_report_{datetime.now().strftime('%Y%m%d')}.md",
                        mime="text/markdown",
                        key="btn_dash_export_md",
                    )
            else:
                st.info("No evaluation data to export yet.")
        else:
            st.info("Backend unavailable.")


# ── Page: Evaluate ────────────────────────────────────────────────────────────
def render_evaluate_page():
    st.markdown("## ⚡ Evaluate")

    docs_raw = api_get("/documents/")
    if docs_raw is None:
        doc_list = []
    elif isinstance(docs_raw, list):
        doc_list = docs_raw
    else:
        doc_list = docs_raw.get("items", [])
    doc_options = {d.get("name", f"Doc {d['id']}"): d.get("id") for d in doc_list}

    models = ["gemini-2.5-flash"]

    eval_tab_single, eval_tab_paste, eval_tab_compare = st.tabs(
        ["🔬 Single Evaluate", "📋 Paste Context", "⚖️ Compare"]
    )

    # ── Single Evaluate ───────────────────────────────────────────────────────
    with eval_tab_single:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        col_left, col_right = st.columns(2)
        with col_left:
            question = st.text_area("Question", key="eval_question", height=80,
                                    placeholder="What question was asked of the LLM?")
            answer = st.text_area("Answer", key="eval_answer", height=150,
                                  placeholder="Paste the LLM answer to evaluate here.")
            ground_truth = st.text_input("Ground Truth (optional)", key="eval_ground_truth",
                                         placeholder="Expected correct answer for comparison")
        with col_right:
            doc_choice = st.selectbox(
                "Document",
                options=["(none)"] + list(doc_options.keys()),
                key="eval_document",
            )
            model_choice = st.selectbox("Model Used", options=models, key="eval_model")
            # Load Context from Document
            if doc_choice != "(none)" and doc_options.get(doc_choice):
                if st.button("📄 Load Context from Document", key="btn_load_doc_ctx"):
                    chunks_data = api_get(f"/documents/{doc_options[doc_choice]}/chunks", params={"max_chunks": 10})
                    if chunks_data and chunks_data.get("chunks"):
                        st.session_state.eval_context = "\n\n".join(chunks_data["chunks"])
                        st.success(f"Loaded {len(chunks_data['chunks'])} chunks from '{doc_choice}'.")
                        st.rerun()
                    else:
                        st.warning("No text content found. Upload the document as a PDF first.")
            context = st.text_area(
                "Context Chunks",
                key="eval_context",
                placeholder="Paste context paragraphs, one per line.\nOr click 'Load Context from Document' to auto-fill from an uploaded PDF.",
                height=150,
            )

        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("Run Evaluation ⚡", key="btn_evaluate", use_container_width=True):
            if not question.strip() or not answer.strip():
                st.error("Question and Answer are required.")
            else:
                steps = [
                    ("RAGAS Metrics", "ragas"),
                    ("LLM Judge", "llm_judge"),
                    ("Hallucination Detection", "hallucination"),
                    ("Confidence Score", "confidence"),
                    ("Saving Results", "save"),
                ]
                step_placeholder = st.empty()
                result = None

                with st.spinner("Running evaluation pipeline..."):
                    for i, (step_name, step_key) in enumerate(steps):
                        lines = []
                        for j, (sn, sk) in enumerate(steps):
                            if j < i:
                                lines.append(f"<span class='step-done'>✅ Step {j+1}: {sn}</span>")
                            elif j == i:
                                lines.append(f"<span class='step-active'>⏳ Step {j+1}: {sn}...</span>")
                            else:
                                lines.append(f"<span class='step-pending'>◯ Step {j+1}: {sn}</span>")
                        step_placeholder.markdown(
                            "<div class='glass-card'>" + "<br>".join(lines) + "</div>",
                            unsafe_allow_html=True,
                        )

                        if i == len(steps) - 1:
                            # Actual API call on last step
                            context_chunks = [c.strip() for c in context.split("\n") if c.strip()]
                            payload = {
                                "question": question,
                                "answer": answer,
                                "context_chunks": context_chunks,
                                "ground_truth": ground_truth or None,
                                "document_id": doc_options.get(doc_choice),
                                "model_used": model_choice,
                            }
                            result = api_post("/evaluate/", json_data=payload)

                # Final step — all done
                all_done = "<br>".join(
                    [f"<span class='step-done'>✅ Step {j+1}: {sn}</span>" for j, (sn, _) in enumerate(steps)]
                )
                step_placeholder.markdown(
                    "<div class='glass-card'>" + all_done + "</div>",
                    unsafe_allow_html=True,
                )

                if result is None:
                    st.warning("Evaluation API unavailable. Check that the backend is running and GOOGLE_API_KEY is set.")
                else:
                    result = _normalize_eval_response(result)
                    st.session_state.last_eval_result = result
                    st.success("Evaluation complete!")

        # Show results
        if st.session_state.last_eval_result:
            r = st.session_state.last_eval_result
            st.markdown("### Evaluation Results")

            conf = float(r.get("confidence_score") or 0)
            conf_color = score_color(conf)

            # Confidence gauge + hall gauge side-by-side
            hall = r.get("hallucination", {})
            hall_rate = float(hall.get("rate") or 0) if hall else 0.0
            gauge_c1, gauge_c2 = st.columns(2)
            with gauge_c1:
                fig_conf_gauge = make_gauge(conf, "Confidence Score", max_val=100)
                st.plotly_chart(fig_conf_gauge, use_container_width=True, key="gauge_confidence_main")
            with gauge_c2:
                hall_inv = (1 - hall_rate) * 100
                fig_hall_gauge = make_gauge(hall_inv, "Grounding Score (100% = no hallucination)", max_val=100)
                st.plotly_chart(fig_hall_gauge, use_container_width=True, key="gauge_hall_main")

            # Radar chart — all 8 dimensions
            ragas = r.get("ragas_metrics", {})
            judge = r.get("llm_judge", {})
            radar_labels = [
                "Faithfulness", "Answer\nRelevancy", "Ctx Precision", "Ctx Recall",
                "Correctness", "Completeness", "Coherence", "Groundedness"
            ]
            radar_values = [
                ragas.get("faithfulness", 0) or 0,
                ragas.get("answer_relevancy", 0) or 0,
                ragas.get("context_precision", 0) or 0,
                ragas.get("context_recall", 0) or 0,
                judge.get("correctness", 0) or 0,
                judge.get("completeness", 0) or 0,
                judge.get("coherence", 0) or 0,
                judge.get("groundedness", 0) or 0,
            ]
            radar_values_pct = [v * 100 for v in radar_values]
            radar_values_closed = radar_values_pct + [radar_values_pct[0]]
            radar_labels_closed = radar_labels + [radar_labels[0]]

            fig_radar = go.Figure(go.Scatterpolar(
                r=radar_values_closed,
                theta=radar_labels_closed,
                fill='toself',
                fillcolor='rgba(245,158,11,0.15)',
                line=dict(color='#f59e0b', width=2),
                marker=dict(size=6, color='#f59e0b'),
                name='Scores',
            ))
            fig_radar.update_layout(
                **{**CHART_LAYOUT, "margin": dict(l=60, r=60, t=60, b=60)},
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(range=[0, 100], tickfont=dict(color="#64748b", size=10),
                                   gridcolor="rgba(255,255,255,0.08)"),
                    angularaxis=dict(tickfont=dict(color="#94a3b8", size=11),
                                    gridcolor="rgba(255,255,255,0.08)"),
                ),
                title=dict(text="Quality Radar — All Dimensions", font=dict(color="#f8fafc", size=14)),
                height=380,
                showlegend=False,
            )
            st.plotly_chart(fig_radar, use_container_width=True, key="chart_radar_main")

            col_ragas, col_judge = st.columns(2)

            with col_ragas:
                st.markdown("#### RAGAS Metrics")
                ragas_display = {
                    "Faithfulness": ragas.get("faithfulness"),
                    "Answer Relevancy": ragas.get("answer_relevancy"),
                    "Context Precision": ragas.get("context_precision"),
                    "Context Recall": ragas.get("context_recall"),
                }
                for label, val in ragas_display.items():
                    if val is not None:
                        color = score_color(val * 100)
                        st.markdown(f"**{label}** — <span style='color:{color};font-weight:600;'>{val:.3f}</span>", unsafe_allow_html=True)
                        st.progress(max(0.0, min(1.0, float(val))), text=None)
                    else:
                        st.markdown(f"**{label}** — <span style='color:#475569;'>N/A</span>", unsafe_allow_html=True)

            with col_judge:
                st.markdown("#### LLM Judge Scores")
                if judge:
                    judge_cols = st.columns(min(len(judge), 4))
                    for idx, (k, v) in enumerate(judge.items()):
                        with judge_cols[idx % len(judge_cols)]:
                            fig_j = make_gauge(float(v or 0) * 100, k.replace("_", " ").title(), max_val=100)
                            st.plotly_chart(fig_j, use_container_width=True, key=f"gauge_judge_{k}")
                else:
                    st.info("LLM Judge scores not available (requires valid API key).")

            # Hallucination
            if hall:
                hall_color = score_color((1 - hall_rate) * 100)
                st.markdown(f"#### Hallucination Detection — <span style='color:{hall_color};'>{hall_rate:.0%} hallucination rate</span>", unsafe_allow_html=True)
                claims = hall.get("claims", [])
                if claims:
                    with st.expander(f"View {len(claims)} analyzed claim(s)", expanded=False):
                        for i, claim in enumerate(claims, 1):
                            if "[SUPPORTED]" in str(claim):
                                icon = "✅"
                            elif "[UNSUPPORTED]" in str(claim):
                                icon = "❌"
                            else:
                                icon = "⚠️"
                            st.markdown(f"{icon} **{i}.** {claim}")
                else:
                    st.success("No claims analyzed (short answer or no context provided).")

            # Judge explanation
            explanation = r.get("_judge_explanation", "")
            if explanation and "Judge error" not in explanation:
                with st.expander("LLM Judge Reasoning", expanded=False):
                    st.markdown(explanation)

            # Strengths & Weaknesses + Recommendations
            st.markdown("---")
            st.markdown("#### Strengths & Weaknesses")
            strengths = []
            weaknesses = []
            recommendations = []

            if conf >= 75:
                strengths.append(f"High overall confidence score ({conf:.1f}%) — answer is well-grounded.")
            elif conf < 50:
                weaknesses.append(f"Low confidence score ({conf:.1f}%) — answer may lack grounding.")
                recommendations.append("Improve context quality or provide more relevant document chunks.")

            faith = ragas.get("faithfulness")
            if faith is not None:
                if faith >= 0.7:
                    strengths.append(f"High faithfulness ({faith:.2f}) — answer closely follows the provided context.")
                elif faith < 0.4:
                    weaknesses.append(f"Low faithfulness ({faith:.2f}) — answer diverges from source context.")
                    recommendations.append("Ensure the LLM answer stays grounded in the retrieved chunks and avoids extrapolation.")

            rel = ragas.get("answer_relevancy")
            if rel is not None:
                if rel >= 0.7:
                    strengths.append(f"Good answer relevancy ({rel:.2f}) — the response addresses the question well.")
                elif rel < 0.4:
                    weaknesses.append(f"Low answer relevancy ({rel:.2f}) — the answer may not fully address the question.")
                    recommendations.append("Refine the prompt or retrieval pipeline to return more question-relevant chunks.")

            if hall_rate > 0.25:
                weaknesses.append(f"High hallucination rate ({hall_rate:.0%}) — significant unsupported claims detected.")
                recommendations.append("Cross-check the answer against the source documents and reduce speculative statements.")
            elif hall_rate == 0.0:
                strengths.append("No hallucinated claims detected — all statements are grounded in context.")
            elif hall_rate < 0.15:
                strengths.append(f"Low hallucination rate ({hall_rate:.0%}) — most claims are well-supported.")

            if judge:
                avg_judge = sum(float(v or 0) for v in judge.values()) / len(judge)
                if avg_judge >= 0.7:
                    strengths.append(f"Strong LLM Judge ratings (avg {avg_judge:.0%}) — good accuracy, completeness and clarity.")
                elif avg_judge < 0.45:
                    weaknesses.append(f"Low LLM Judge ratings (avg {avg_judge:.0%}) — answer quality needs improvement.")
                    recommendations.append("Consider using a more capable model or better prompt engineering to improve answer quality.")

            sw_col1, sw_col2 = st.columns(2)
            with sw_col1:
                if strengths:
                    st.markdown("**Strengths**")
                    for s in strengths:
                        st.markdown(f"✅ {s}")
                else:
                    st.markdown("**Strengths**")
                    st.markdown("*No notable strengths identified.*")
            with sw_col2:
                if weaknesses:
                    st.markdown("**Areas for Improvement**")
                    for w in weaknesses:
                        st.markdown(f"⚠️ {w}")
                else:
                    st.markdown("**Areas for Improvement**")
                    st.markdown("*No significant weaknesses detected.*")

            if recommendations:
                st.markdown("#### Recommendations")
                for idx, rec in enumerate(recommendations, 1):
                    st.markdown(f"**{idx}.** {rec}")

            # Export this result
            st.markdown("---")
            st.markdown("#### Export This Result")
            single_r = [r]
            exp_r1, exp_r2, exp_r3 = st.columns(3)
            with exp_r1:
                csv_r = pd.DataFrame(single_r).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Export CSV",
                    data=csv_r,
                    file_name=f"eval_result_{r.get('id', 'latest')}.csv",
                    mime="text/csv",
                    key="btn_eval_result_csv",
                )
            with exp_r2:
                if st.button("📄 Generate PDF", key="btn_eval_result_pdf"):
                    pdf_b_r = generate_pdf_report(single_r)
                    st.download_button(
                        "Download PDF",
                        data=pdf_b_r,
                        file_name=f"eval_result_{r.get('id', 'latest')}.pdf",
                        mime="application/pdf",
                        key="btn_dl_eval_result_pdf",
                    )
            with exp_r3:
                md_r = generate_markdown_report(single_r)
                st.download_button(
                    "📝 Export Markdown",
                    data=md_r.encode("utf-8"),
                    file_name=f"eval_result_{r.get('id', 'latest')}.md",
                    mime="text/markdown",
                    key="btn_eval_result_md",
                )

    # ── Paste Context ─────────────────────────────────────────────────────────
    with eval_tab_paste:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("**Paste a full QA block with context for rapid evaluation.**")
        pc_question = st.text_area("Question", key="pc_question", height=60)
        pc_answer = st.text_area("Answer", key="pc_answer", height=120)
        pc_context = st.text_area("Context (paste full passage)", key="pc_context", height=200,
                                  placeholder="Paste the entire source document excerpt here.")
        pc_model = st.selectbox("Model", options=models, key="pc_model")
        if st.button("Evaluate ⚡", key="btn_pc_evaluate", use_container_width=True):
            if not pc_question.strip() or not pc_answer.strip():
                st.error("Question and Answer are required.")
            else:
                with st.spinner("Evaluating..."):
                    payload = {
                        "question": pc_question, "answer": pc_answer,
                        "context_chunks": [pc_context] if pc_context.strip() else ["(no context provided)"],
                        "model_used": pc_model,
                    }
                    result = api_post("/evaluate/", json_data=payload)
                if result is None:
                    st.warning("Evaluation API unavailable. Check the backend is running and GOOGLE_API_KEY is set.")
                else:
                    result = _normalize_eval_response(result)
                    conf = result.get("confidence_score", 0)
                    st.success(f"Confidence Score: **{conf:.1f}%**")
                    ragas = result.get("ragas_metrics", {})
                    if ragas:
                        st.markdown("**RAGAS Metrics:**")
                        for k, v in ragas.items():
                            st.progress(float(v), text=f"{k.replace('_',' ').title()}: {v:.2f}")
                    hall = result.get("hallucination", {})
                    if hall.get("rate") is not None:
                        hall_rate = hall["rate"]
                        hall_color = score_color((1 - hall_rate) * 100)
                        st.markdown(f"Hallucination: <span style='color:{hall_color};font-weight:600;'>{hall_rate:.0%}</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Compare ───────────────────────────────────────────────────────────────
    with eval_tab_compare:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("**Compare two answers side-by-side for the same question and context.**")
        cmp_question = st.text_area("Question", key="cmp_question", height=60)
        cmp_context = st.text_area("Shared Context", key="compare_context", height=100)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("##### Answer A")
            ans_a = st.text_area("", key="compare_a", height=160, label_visibility="collapsed")
        with col_b:
            st.markdown("##### Answer B")
            ans_b = st.text_area("", key="compare_b", height=160, label_visibility="collapsed")

        if st.button("Compare Both ⚡", key="btn_compare", use_container_width=True):
            if not cmp_question.strip() or not ans_a.strip() or not ans_b.strip():
                st.error("Question and both answers are required.")
            else:
                with st.spinner("Evaluating both answers..."):
                    _ctx = [cmp_context] if cmp_context.strip() else ["(no context provided)"]
                    payload_a = {"question": cmp_question, "answer": ans_a, "context_chunks": _ctx}
                    payload_b = {"question": cmp_question, "answer": ans_b, "context_chunks": _ctx}
                    res_a_raw = api_post("/evaluate/", json_data=payload_a)
                    res_b_raw = api_post("/evaluate/", json_data=payload_b)

                if res_a_raw is None or res_b_raw is None:
                    st.warning("Evaluation API unavailable — could not complete comparison. Check the backend is running and GOOGLE_API_KEY is set.")
                else:
                    res_a = _normalize_eval_response(res_a_raw)
                    res_b = _normalize_eval_response(res_b_raw)
                    conf_a = res_a.get("confidence_score", 0)
                    conf_b = res_b.get("confidence_score", 0)

                    col_ra, col_rb = st.columns(2)
                    all_metrics = list(set(
                        list(res_a.get("ragas_metrics", {}).keys()) +
                        list(res_b.get("ragas_metrics", {}).keys())
                    ))

                    with col_ra:
                        st.markdown("##### Answer A Results")
                        st.markdown(f"<div style='font-size:1.8rem;font-weight:700;color:{score_color(conf_a)};'>{conf_a:.1f}%</div>", unsafe_allow_html=True)
                        for m in all_metrics:
                            v = float(res_a.get("ragas_metrics", {}).get(m, 0))
                            st.progress(v, text=f"{m.replace('_',' ').title()}: {v:.2f}")
                        hall_a = res_a.get("hallucination", {}).get("rate", 0)
                        st.markdown(f"Hallucination: **{hall_a:.0%}**")

                    with col_rb:
                        st.markdown("##### Answer B Results")
                        st.markdown(f"<div style='font-size:1.8rem;font-weight:700;color:{score_color(conf_b)};'>{conf_b:.1f}%</div>", unsafe_allow_html=True)
                        for m in all_metrics:
                            v = float(res_b.get("ragas_metrics", {}).get(m, 0))
                            st.progress(v, text=f"{m.replace('_',' ').title()}: {v:.2f}")
                        hall_b = res_b.get("hallucination", {}).get("rate", 0)
                        st.markdown(f"Hallucination: **{hall_b:.0%}**")

                    winner = "A" if conf_a >= conf_b else "B"
                    st.success(f"Answer **{winner}** scores higher overall ({max(conf_a, conf_b):.1f}% vs {min(conf_a, conf_b):.1f}%)")

        st.markdown("</div>", unsafe_allow_html=True)


# ── Page: Batch Evaluate ──────────────────────────────────────────────────────
def render_batch_page():
    st.markdown("## 📦 Batch Evaluate")

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("**Upload a CSV** with columns: `question`, `answer`, `context`, `ground_truth` (optional), `model_used` (optional).")
    st.markdown("**Or paste JSON** array of objects with the same fields.")

    batch_tab_csv, batch_tab_json = st.tabs(["📁 Upload CSV", "🔤 Paste JSON"])

    with batch_tab_csv:
        uploaded = st.file_uploader(
            "Upload CSV file",
            type=["csv"],
            key="batch_file",
            help="Required columns: question, answer, context",
        )
        if uploaded:
            df_preview = pd.read_csv(uploaded)
            st.markdown("**Preview (first 5 rows):**")
            st.dataframe(df_preview.head(5), use_container_width=True, key="df_batch_preview")
            st.markdown(f"Total rows: **{len(df_preview)}**")

            if st.button("Submit Batch ⚡", key="btn_batch_submit", use_container_width=True):
                required_cols = {"question", "answer"}
                if not required_cols.issubset(set(df_preview.columns)):
                    st.error(f"CSV must have columns: {required_cols}")
                else:
                    progress_bar = st.progress(0, text="Starting batch evaluation...")
                    results_batch = []
                    total = len(df_preview)

                    for i, row in df_preview.iterrows():
                        pct = int(((i + 1) / total) * 100)
                        progress_bar.progress(pct / 100, text=f"Evaluating row {i+1}/{total}...")
                        payload = {
                            "question": str(row.get("question", "")),
                            "answer": str(row.get("answer", "")),
                            "context_chunks": [str(row.get("context", "(no context)"))],
                            "ground_truth": str(row.get("ground_truth", "")) or None,
                            "model_used": str(row.get("model_used", "gemini-2.5-flash")),
                        }
                        res = api_post("/evaluate/", json_data=payload)
                        if res is None:
                            st.warning(f"Row {i+1}: Evaluation failed (API error).")
                            results_batch.append({
                                "question": payload["question"][:80],
                                "answer": payload["answer"][:80],
                                "confidence_score": None,
                                "faithfulness": None,
                                "hallucination_rate": None,
                                "status": "failed",
                            })
                        else:
                            res = _normalize_eval_response(res)
                            results_batch.append({
                                "question": payload["question"][:80],
                                "answer": payload["answer"][:80],
                                "confidence_score": res.get("confidence_score"),
                                "faithfulness": res.get("faithfulness") or res.get("ragas_metrics", {}).get("faithfulness"),
                                "hallucination_rate": res.get("hallucination_rate") or res.get("hallucination", {}).get("rate"),
                                "status": "ok",
                            })

                    progress_bar.progress(1.0, text="Complete!")
                    st.success(f"Batch evaluation complete — {total} items processed.")

                    df_results = pd.DataFrame(results_batch)
                    st.dataframe(df_results, use_container_width=True, key="df_batch_results")

                    csv_bytes = df_results.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Results CSV",
                        data=csv_bytes,
                        file_name=f"evalmind_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        key="btn_batch_download_csv",
                    )

    with batch_tab_json:
        json_input = st.text_area(
            "Paste JSON array",
            key="batch_json",
            height=200,
            placeholder='[\n  {"question": "...", "answer": "...", "context": "..."},\n  ...\n]',
        )
        if st.button("Submit JSON Batch", key="btn_batch_json_submit", use_container_width=True):
            if not json_input.strip():
                st.error("Please paste a JSON array.")
            else:
                try:
                    items = json.loads(json_input)
                    if not isinstance(items, list):
                        st.error("JSON must be an array of objects.")
                    else:
                        df_json = pd.DataFrame(items)
                        st.markdown("**Preview:**")
                        st.dataframe(df_json.head(5), use_container_width=True, key="df_batch_json_preview")
                        st.info(f"{len(items)} items ready. Click 'Submit Batch' after uploading as CSV or use the API directly.")
                except json.JSONDecodeError as e:
                    st.error(f"Invalid JSON: {e}")

    st.markdown("</div>", unsafe_allow_html=True)


# ── Page: Results History ─────────────────────────────────────────────────────
def render_history_page():
    st.markdown("## 📜 Results History")

    # Filters
    with st.expander("🔍 Filters", expanded=True):
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            date_from = st.date_input("From Date", key="filter_date_from",
                                      value=datetime.now().date() - timedelta(days=30))
        with fc2:
            date_to = st.date_input("To Date", key="filter_date_to", value=datetime.now().date())
        with fc3:
            _docs_raw = api_get("/documents/")
            if _docs_raw is None:
                doc_list = []
            elif isinstance(_docs_raw, list):
                doc_list = _docs_raw
            else:
                doc_list = _docs_raw.get("items", [])
            doc_names = ["All"] + [d.get("name", "") for d in doc_list]
            filter_doc = st.selectbox("Document", options=doc_names, key="filter_document")
        with fc4:
            filter_model = st.selectbox("Model", key="filter_model",
                                        options=["All", "gemini-2.5-flash"])

        conf_min, conf_max = st.slider("Confidence Range", 0, 100, (0, 100), key="filter_confidence_range")

        if st.button("Apply Filters", key="btn_filter", use_container_width=False):
            st.session_state.history_page = 1

    # Fetch results
    params = {
        "date_from": str(date_from),
        "date_to": str(date_to),
        "limit": 10,
        "offset": (st.session_state.get("history_page", 1) - 1) * 10,
    }
    if filter_doc != "All":
        params["document_name"] = filter_doc
    if filter_model != "All":
        params["model_used"] = filter_model

    resp = api_get("/evaluate/", params=params)
    if resp is None:
        st.warning("Backend API unavailable. Start the server with: `uvicorn api.main:app --reload`")
        return
    results = resp.get("items", resp) if isinstance(resp, dict) else resp
    total_count = resp.get("total", len(results)) if isinstance(resp, dict) else len(results)

    # Filter by confidence locally on demo data
    results = [r for r in results if conf_min <= (r.get("confidence_score") or 0) <= conf_max]

    st.markdown(f"**{len(results)} results** found.")

    if results:
        df = pd.DataFrame(results)
        display_cols = [c for c in ["id", "question", "confidence_score", "faithfulness",
                                    "hallucination_rate", "model_used", "document_name", "created_at"]
                        if c in df.columns]
        st.dataframe(df[display_cols], use_container_width=True, key="df_history_results")

        # Row detail expanders
        for i, r in enumerate(results[:5]):
            q_short = str(r.get("question", ""))[:60]
            with st.expander(f"Details: {q_short}...", expanded=False):
                d1, d2, d3 = st.columns(3)
                conf_val = float(r.get("confidence_score") or 0)
                faith_val = float(r.get("faithfulness") or 0)
                hall_val = float(r.get("hallucination_rate") or 0)
                with d1:
                    st.metric("Confidence", f"{conf_val:.1f}%")
                with d2:
                    st.metric("Faithfulness", f"{faith_val:.2f}")
                with d3:
                    st.metric("Hallucination Rate", f"{hall_val:.2f}")
                st.markdown(f"**Question:** {r.get('question', '')}")
                st.markdown(f"**Answer:** {r.get('answer', '')}")
                st.markdown(f"**Model:** {r.get('model_used', '')} | **Date:** {r.get('created_at', '')}")

                # Export this single result
                single_result = [r]
                export_c1, export_c2, export_c3 = st.columns(3)
                with export_c1:
                    single_csv = pd.DataFrame(single_result).to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "📥 CSV",
                        data=single_csv,
                        file_name=f"eval_{r.get('id', i)}.csv",
                        mime="text/csv",
                        key=f"btn_single_csv_{i}",
                    )
                with export_c2:
                    if st.button("📄 PDF", key=f"btn_single_pdf_{i}"):
                        pdf_b = generate_pdf_report(single_result)
                        st.download_button(
                            "Download PDF",
                            data=pdf_b,
                            file_name=f"eval_{r.get('id', i)}.pdf",
                            mime="application/pdf",
                            key=f"btn_dl_single_pdf_{i}",
                        )
                with export_c3:
                    md_s = generate_markdown_report(single_result)
                    st.download_button(
                        "📝 Markdown",
                        data=md_s.encode("utf-8"),
                        file_name=f"eval_{r.get('id', i)}.md",
                        mime="text/markdown",
                        key=f"btn_single_md_{i}",
                    )

        # Export buttons
        st.markdown("---")
        exp1, exp2, exp3 = st.columns(3)
        with exp1:
            csv_data = df[display_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export CSV",
                data=csv_data,
                file_name=f"evalmind_results_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                key="btn_export_csv",
            )
        with exp2:
            if st.button("📄 Export PDF", key="btn_export_pdf"):
                with st.spinner("Generating PDF..."):
                    pdf_bytes = generate_pdf_report(results)
                st.download_button(
                    "Download PDF",
                    data=pdf_bytes,
                    file_name=f"evalmind_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf",
                    key="btn_download_pdf",
                )
        with exp3:
            md_str = generate_markdown_report(results)
            st.download_button(
                "📝 Export Markdown",
                data=md_str.encode("utf-8"),
                file_name=f"evalmind_report_{datetime.now().strftime('%Y%m%d')}.md",
                mime="text/markdown",
                key="btn_export_md",
            )

        # Pagination
        st.markdown("---")
        current_page = st.session_state.get("history_page", 1)
        pages_total = max(1, (total_count + 9) // 10)
        pcol_prev, pcol_info, pcol_next = st.columns([1, 2, 1])
        with pcol_prev:
            if st.button("◀ Previous", key="btn_prev_results", disabled=current_page <= 1):
                st.session_state.history_page = current_page - 1
                st.rerun()
        with pcol_info:
            st.markdown(f"<div style='text-align:center;color:#94a3b8;'>Page {current_page} / {pages_total}</div>", unsafe_allow_html=True)
        with pcol_next:
            if st.button("Next ▶", key="btn_next_results", disabled=current_page >= pages_total):
                st.session_state.history_page = current_page + 1
                st.rerun()
    else:
        st.info("No results match the current filters.")


# ── Page: Conversations ───────────────────────────────────────────────────────
def render_conversations_page():
    st.markdown("## 💬 Conversations")

    sessions_raw = api_get("/history/")
    if sessions_raw is None:
        st.warning("Backend API unavailable.")
        return
    sessions = sessions_raw.get("items", []) if isinstance(sessions_raw, dict) else sessions_raw

    if not sessions:
        st.info("No conversation sessions found. Conversations are created automatically when you run an evaluation with a session_id.")
        return

    # Backend returns session_id; demo data uses label/id
    session_labels = {
        s.get("label") or s.get("session_id", f"Session {i}"): s.get("session_id") or s.get("id")
        for i, s in enumerate(sessions)
    }
    selected_label = st.selectbox("Select Session", options=list(session_labels.keys()), key="session_select")
    selected_id = session_labels.get(selected_label)

    col_h, col_btn = st.columns([3, 1])
    with col_btn:
        if st.button("🗑️ Clear Session", key="btn_clear_session"):
            if api_delete(f"/history/{selected_id}"):
                st.success("Session cleared.")
                st.rerun()
            else:
                st.error("Could not clear session.")

    st.markdown("---")

    msgs_raw = api_get(f"/history/{selected_id}") if selected_id else None
    if msgs_raw is None:
        st.info("Could not load messages for this session.")
        return
    elif isinstance(msgs_raw, dict):
        messages = msgs_raw.get("items", [])
    else:
        messages = msgs_raw

    if not messages:
        st.info("No messages in this session.")
        return

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        ts = msg.get("timestamp", msg.get("created_at", ""))
        icon = "👤" if role == "user" else "🤖"
        css_class = "chat-user" if role == "user" else "chat-assistant"
        align = "right" if role == "user" else "left"
        st.markdown(
            f"<div class='{css_class}'>"
            f"<span style='font-size:0.75rem;color:#94a3b8;'>{icon} {role.upper()} • {ts}</span><br>"
            f"<div style='margin-top:6px;'>{content}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ── Page: Alerts ──────────────────────────────────────────────────────────────
def render_alerts_page():
    st.markdown("## 🔔 Alerts")

    af1, af2, af3 = st.columns([2, 2, 1])
    with af1:
        severity_filter = st.selectbox(
            "Severity", ["all", "critical", "warning", "info"],
            key="alert_severity_filter",
        )
    with af2:
        resolved_filter = st.selectbox(
            "Status", ["unresolved", "resolved", "all"],
            key="alert_resolved_filter",
        )
    with af3:
        if st.button("Mark All Resolved", key="btn_resolve_all"):
            result = api_post("/alerts/resolve-all", json_data={})
            if result is not None:
                st.success("All alerts marked resolved.")
            else:
                st.info("API unavailable.")
            st.rerun()

    st.markdown("---")

    # Map frontend filter strings to backend boolean param
    alert_params = {}
    if severity_filter != "all":
        alert_params["severity"] = severity_filter
    if resolved_filter == "resolved":
        alert_params["is_resolved"] = "true"
    elif resolved_filter == "unresolved":
        alert_params["is_resolved"] = "false"

    alerts_resp = api_get("/alerts/", params=alert_params)
    if alerts_resp is None:
        st.warning("Backend API unavailable.")
        return
    alerts = alerts_resp if isinstance(alerts_resp, list) else alerts_resp.get("items", [])

    # Local filter on demo data
    if severity_filter != "all":
        alerts = [a for a in alerts if a.get("severity") == severity_filter]
    if resolved_filter == "unresolved":
        alerts = [a for a in alerts if not a.get("is_resolved")]
    elif resolved_filter == "resolved":
        alerts = [a for a in alerts if a.get("is_resolved")]

    if not alerts:
        st.success("No alerts match the current filters.")
        return

    for alert in alerts:
        sev = alert.get("severity", "info")
        colors = {"critical": ("#ef4444", "rgba(239,68,68,0.1)"), "warning": ("#f59e0b", "rgba(245,158,11,0.1)"), "info": ("#3b82f6", "rgba(59,130,246,0.1)")}
        text_color, bg_color = colors.get(sev, ("#94a3b8", "rgba(255,255,255,0.04)"))
        resolved = alert.get("is_resolved", False)
        status_label = "✅ Resolved" if resolved else "🔴 Active"

        col_msg, col_btn = st.columns([5, 1])
        with col_msg:
            st.markdown(
                f"<div style='background:{bg_color};border:1px solid {text_color}33;border-radius:12px;padding:14px;margin-bottom:10px;'>"
                f"<div style='display:flex;justify-content:space-between;margin-bottom:6px;'>"
                f"<span style='color:{text_color};font-weight:700;text-transform:uppercase;font-size:0.75rem;'>{sev}</span>"
                f"<span style='font-size:0.75rem;color:#475569;'>{alert.get('created_at','')}</span>"
                f"</div>"
                f"<div style='color:#f8fafc;font-size:0.9rem;'>{alert.get('message','')}</div>"
                f"<div style='margin-top:8px;font-size:0.75rem;color:#64748b;'>{status_label}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with col_btn:
            if not resolved:
                if st.button("Resolve", key=f"btn_resolve_{alert.get('id', id(alert))}"):
                    result = api_put(f"/alerts/{alert.get('id')}/resolve")
                    if result is not None:
                        st.success("Alert resolved.")
                    else:
                        st.info("API unavailable.")
                    st.rerun()
            else:
                st.markdown("<div style='color:#10b981;font-size:0.8rem;margin-top:30px;'>Resolved</div>", unsafe_allow_html=True)


# ── Page: Documents ───────────────────────────────────────────────────────────
def render_documents_page():
    st.markdown("## 📂 Documents")

    # ── Upload PDF section ─────────────────────────────────────────────────────
    with st.expander("⬆️ Upload PDF Document", expanded=False):
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        uploaded_pdf = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            key="doc_upload_pdf",
            help="Uploaded PDFs are parsed, chunked, and stored. They appear immediately below.",
        )
        if uploaded_pdf is not None:
            col_up1, col_up2 = st.columns([3, 1])
            with col_up1:
                st.markdown(f"**{uploaded_pdf.name}** — {len(uploaded_pdf.getvalue()) // 1024} KB")
            with col_up2:
                if st.button("Upload ⬆️", key="btn_doc_upload_submit", use_container_width=True):
                    with st.spinner("Uploading and parsing PDF..."):
                        upload_result = api_upload_file(
                            "/documents/upload",
                            file_bytes=uploaded_pdf.getvalue(),
                            filename=uploaded_pdf.name,
                        )
                    if upload_result:
                        chunk_count = upload_result.get("chunk_count", 0)
                        doc_name = upload_result.get("name", uploaded_pdf.name)
                        st.success(f"Uploaded '{doc_name}' — {chunk_count} text chunk(s) extracted.")
                        st.rerun()
                    else:
                        st.error("Upload failed. Check that the backend is running.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    # ── Fetch document list ────────────────────────────────────────────────────
    _docs_raw = api_get("/documents/")
    if _docs_raw is None:
        st.warning("Backend API unavailable. Start the backend with: `uvicorn api.main:app --reload`")
        return
    elif isinstance(_docs_raw, list):
        docs = _docs_raw
        _api_available = True
    else:
        docs = _docs_raw.get("items", [])
        _api_available = True

    # ── Detail view ────────────────────────────────────────────────────────────
    if st.session_state.get("selected_doc_id"):
        doc_id = st.session_state.selected_doc_id
        doc = next((d for d in docs if d.get("id") == doc_id), None)
        if doc:
            st.markdown(f"### 📄 {doc.get('name', 'Document')}")

            btn_col_back, btn_col_delete = st.columns([3, 1])
            with btn_col_back:
                if st.button("← Back to Documents", key="btn_back_docs"):
                    st.session_state.selected_doc_id = None
                    st.rerun()
            with btn_col_delete:
                if _api_available and st.button("🗑️ Delete Document", key="btn_delete_doc"):
                    if api_delete(f"/documents/{doc_id}"):
                        st.success(f"Document '{doc.get('name')}' deleted.")
                        st.session_state.selected_doc_id = None
                        st.rerun()

            col_d1, col_d2, col_d3, col_d4 = st.columns(4)
            with col_d1:
                st.metric("Total Evaluations", doc.get("total_evaluations", 0))
            with col_d2:
                st.metric("Avg Confidence", f"{doc.get('avg_confidence', 0):.1f}%")
            with col_d3:
                st.metric("Text Chunks", doc.get("chunk_count", 0))
            with col_d4:
                st.metric("Document ID", doc.get("id", "—"))

            eval_resp = api_get(f"/documents/{doc_id}/evaluations", params={"limit": 20})
            if eval_resp is None:
                doc_evals = []
            elif isinstance(eval_resp, dict):
                doc_evals = eval_resp.get("items", [])
            else:
                doc_evals = eval_resp

            if doc_evals:
                df_doc = pd.DataFrame(doc_evals)
                st.dataframe(df_doc, use_container_width=True, key="df_doc_evals")
            else:
                st.info("No evaluations for this document yet.")
            return

    # ── Grid display ───────────────────────────────────────────────────────────
    if not docs:
        st.info("No documents found. Upload a PDF above to get started.")
        return

    cols_per_row = 3
    for row_start in range(0, len(docs), cols_per_row):
        row_docs = docs[row_start:row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, doc in zip(cols, row_docs):
            with col:
                conf = doc.get("avg_confidence", 0)
                conf_color = score_color(conf)
                chunk_info = f" • {doc.get('chunk_count', 0)} chunks" if doc.get("chunk_count") else ""
                st.markdown(
                    f"<div class='doc-card'>"
                    f"<div style='font-size:1.5rem;margin-bottom:8px;'>📄</div>"
                    f"<div style='font-weight:600;color:#f8fafc;margin-bottom:4px;'>{doc.get('name','Document')}</div>"
                    f"<div style='font-size:0.8rem;color:#94a3b8;margin-bottom:8px;'>{doc.get('total_evaluations', 0)} evaluations{chunk_info}</div>"
                    f"<div style='font-size:1.2rem;font-weight:700;color:{conf_color};'>{conf:.1f}%</div>"
                    f"<div style='font-size:0.75rem;color:#64748b;'>avg confidence</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button("View Details", key=f"btn_doc_{doc.get('id', row_start)}"):
                    st.session_state.selected_doc_id = doc.get("id")
                    st.rerun()


# ── Page: Cost Tracker ────────────────────────────────────────────────────────
def render_cost_page():
    st.markdown("## 💰 Cost Tracker")

    stats = api_get("/analytics/stats")
    if stats is None:
        st.warning("Backend API unavailable.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Today's Cost", f"${stats.get('total_cost_today', 0.0):.4f}")
    with c2:
        st.metric("This Month", f"${stats.get('total_cost_month', 0.0):.2f}")
    with c3:
        st.metric("All Time", f"${stats.get('total_cost_all', 0.0):.2f}")

    st.markdown("---")

    cost_data = api_get("/analytics/cost/daily")
    df_cost = pd.DataFrame(cost_data) if cost_data else pd.DataFrame()

    col_daily, col_model = st.columns(2)

    with col_daily:
        st.markdown("#### Daily Cost — Last 30 Days")
        if not df_cost.empty and "date" in df_cost.columns and "cost" in df_cost.columns:
            fig_daily = go.Figure(go.Bar(
                x=df_cost["date"],
                y=df_cost["cost"],
                marker=dict(
                    color=df_cost["cost"],
                    colorscale=[[0, "rgba(245,158,11,0.3)"], [1, "#f59e0b"]],
                    showscale=False,
                ),
                hovertemplate="Date: %{x}<br>Cost: $%{y:.4f}<extra></extra>",
            ))
            fig_daily.update_layout(**CHART_LAYOUT, title="Daily API Cost (USD)", height=300)
            st.plotly_chart(fig_daily, use_container_width=True, key="chart_daily_cost")
        else:
            st.info("No cost records yet. Costs are tracked automatically when evaluations run.")

    with col_model:
        st.markdown("#### Cost by Model")
        if not df_cost.empty and "model" in df_cost.columns and "cost" in df_cost.columns:
            df_model = df_cost.groupby("model")["cost"].sum().reset_index()
            fig_pie = go.Figure(go.Pie(
                labels=df_model["model"],
                values=df_model["cost"],
                hole=0.5,
                marker=dict(colors=["#f59e0b", "#10b981", "#3b82f6", "#ec4899", "#8b5cf6"]),
                textfont=dict(color="#f8fafc"),
            ))
            fig_pie.update_layout(**CHART_LAYOUT, title="Cost Distribution by Model", height=300, showlegend=True)
            st.plotly_chart(fig_pie, use_container_width=True, key="chart_cost_pie_model")
        else:
            st.info("No model cost data yet.")

    st.markdown("#### Cost by Document")
    doc_cost = api_get("/analytics/cost/by-document")
    if doc_cost:
        df_doc_cost = pd.DataFrame(doc_cost)
        if not df_doc_cost.empty:
            doc_col = "document" if "document" in df_doc_cost.columns else df_doc_cost.columns[0]
            cost_col = "cost" if "cost" in df_doc_cost.columns else df_doc_cost.columns[1]
            fig_doc = go.Figure(go.Bar(
                x=df_doc_cost[doc_col],
                y=df_doc_cost[cost_col],
                marker=dict(color="#f59e0b", opacity=0.8),
                hovertemplate="%{x}: $%{y:.4f}<extra></extra>",
            ))
            fig_doc.update_layout(**CHART_LAYOUT, title="Cost per Document (USD)", height=280)
            st.plotly_chart(fig_doc, use_container_width=True, key="chart_cost_by_doc")
    else:
        st.info("No document cost data yet.")

    st.markdown("#### Detailed Cost Records")
    if not df_cost.empty:
        st.dataframe(df_cost, use_container_width=True, key="df_cost_records")
    else:
        st.info("No cost records yet.")


# ── Page: Admin Panel ─────────────────────────────────────────────────────────
def render_admin_page():
    if st.session_state.user and st.session_state.user.get("role") != "admin":
        st.error("Access denied. Admin only.")
        return

    st.markdown("## 🛡️ Admin Panel")

    # Admin Stats — remap backend field names to frontend display keys
    _raw_stats = api_get("/admin/stats")
    if _raw_stats is None:
        st.warning("Admin stats unavailable. Check the backend is running.")
        _raw_stats = {}
    avg_faith = _raw_stats.get("avg_faithfulness", 0.0)
    admin_stats = {
        "total_users": _raw_stats.get("total_users", 0),
        "total_evaluations": _raw_stats.get("total_evaluations", 0),
        "total_documents": _raw_stats.get("total_documents", 0),
        "evaluations_today": _raw_stats.get("daily_evaluations", 0),
        "total_alerts": _raw_stats.get("active_alerts", 0),
        "resolved_alerts": _raw_stats.get("resolved_alerts", 0),
        "total_cost": _raw_stats.get("total_cost_usd", 0.0),
        "avg_confidence": round(avg_faith * 100, 1) if avg_faith <= 1.0 else round(avg_faith, 1),
    }

    st.markdown("### System Statistics")
    stat_keys = [
        ("Total Users", "total_users"),
        ("Total Evaluations", "total_evaluations"),
        ("Total Documents", "total_documents"),
        ("Evals Today", "evaluations_today"),
        ("Total Alerts", "total_alerts"),
        ("Resolved Alerts", "resolved_alerts"),
        ("Total Cost ($)", "total_cost"),
        ("Avg Confidence", "avg_confidence"),
    ]
    row1 = st.columns(4)
    row2 = st.columns(4)
    for idx, (label, key) in enumerate(stat_keys):
        col = row1[idx] if idx < 4 else row2[idx - 4]
        val = admin_stats.get(key, 0)
        with col:
            if isinstance(val, float):
                st.metric(label, f"{val:.1f}")
            else:
                st.metric(label, f"{val:,}")

    st.markdown("---")

    # User Management
    st.markdown("### User Management")
    users_resp = api_get("/admin/users")
    if users_resp is None:
        st.info("Could not load users.")
        users = []
    elif isinstance(users_resp, list):
        users = users_resp
    else:
        users = users_resp.get("items", [])

    for user in users:
        uc1, uc2, uc3, uc4, uc5 = st.columns([2, 2, 1, 1, 1])
        with uc1:
            st.markdown(f"**{user.get('username', '')}**")
        with uc2:
            st.markdown(f"<span style='color:#64748b;font-size:0.85rem;'>{user.get('email', '')}</span>", unsafe_allow_html=True)
        with uc3:
            # Backend UserAdminResponse uses eval_count, not evaluations
            eval_count = user.get('eval_count', user.get('evaluations', 0))
            st.markdown(f"{eval_count} evals")
        with uc4:
            new_role = st.selectbox(
                "Role",
                options=["user", "admin", "viewer"],
                index=["user", "admin", "viewer"].index(user.get("role", "user")),
                key=f"role_select_{user.get('id', id(user))}",
                label_visibility="collapsed",
            )
        with uc5:
            if st.button("Update", key=f"btn_role_update_{user.get('id', id(user))}"):
                result = api_put(f"/admin/users/{user.get('id')}/role", data={"role": new_role})
                if result:
                    st.success(f"Role updated for {user.get('username', '')}.")
                else:
                    st.info("API unavailable.")

    st.markdown("---")

    # Worst models
    st.markdown("### Model Performance")
    model_stats = api_get("/admin/model-performance")
    if model_stats is not None:
        df_models = pd.DataFrame(model_stats)
        if not df_models.empty:
            st.dataframe(df_models, use_container_width=True, key="df_admin_models")
        else:
            st.info("No model performance data yet.")
    else:
        st.info("Could not load model performance data.")

    st.markdown("---")

    # System health
    st.markdown("### System Health")
    health = api_get("/admin/health") or {}
    if not health:
        st.info("Could not load system health.")
    hc1, hc2, hc3, hc4 = st.columns(4)
    service_cols = [hc1, hc2, hc3, hc4]
    services = list(health.items())
    for idx, (service, status) in enumerate(services[:4]):
        with service_cols[idx]:
            icon = "✅" if status == "ok" else ("⚠️" if status == "warning" else "❌")
            css_cls = "status-ok" if status == "ok" else ("status-warn" if status == "warning" else "status-error")
            st.markdown(
                f"<div class='glass-card' style='text-align:center;padding:16px;'>"
                f"<div style='font-size:1.5rem;'>{icon}</div>"
                f"<div style='font-weight:600;color:#f8fafc;text-transform:capitalize;'>{service}</div>"
                f"<div class='{css_cls}'>{status.upper()}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ── Main router ────────────────────────────────────────────────────────────────
def main():
    init_session()
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    render_sidebar()

    if not st.session_state.token:
        render_login_page()
    elif st.session_state.page == "dashboard":
        render_dashboard_page()
    elif st.session_state.page == "evaluate":
        render_evaluate_page()
    elif st.session_state.page == "batch":
        render_batch_page()
    elif st.session_state.page == "history":
        render_history_page()
    elif st.session_state.page == "conversations":
        render_conversations_page()
    elif st.session_state.page == "alerts":
        render_alerts_page()
    elif st.session_state.page == "documents":
        render_documents_page()
    elif st.session_state.page == "cost":
        render_cost_page()
    elif st.session_state.page == "admin":
        render_admin_page()
    else:
        st.session_state.page = "dashboard"
        st.rerun()


if __name__ == "__main__":
    main()
