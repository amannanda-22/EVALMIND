"""
Analytics routes — dashboard-level aggregates that the frontend expects.
All endpoints are read-only and map exactly to the field names the frontend uses.
"""
from dotenv import load_dotenv
load_dotenv(override=True)

from datetime import datetime, date, timedelta, timezone
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.auth.utils import get_current_active_user
from database.connection import get_db
from database.models import Alert, CostTracking, Document, Evaluation, User

logger = structlog.get_logger()

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/stats")
def get_dashboard_stats(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Dashboard KPIs used by the frontend dashboard page."""
    q = db.query(Evaluation)
    if current_user.role != "admin":
        q = q.filter(Evaluation.user_id == current_user.id)

    agg = q.with_entities(
        func.count(Evaluation.id).label("total"),
        func.avg(Evaluation.confidence_score).label("avg_conf"),
        func.avg(Evaluation.faithfulness).label("avg_faith"),
        func.avg(Evaluation.hallucination_rate).label("avg_hall"),
        func.sum(Evaluation.cost_usd).label("total_cost"),
    ).first()

    now_utc = datetime.now(timezone.utc)
    today_start = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    month_start = now_utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    today_cost = (
        q.with_entities(func.sum(Evaluation.cost_usd))
        .filter(Evaluation.created_at >= today_start)
        .scalar() or 0.0
    )
    month_cost = (
        q.with_entities(func.sum(Evaluation.cost_usd))
        .filter(Evaluation.created_at >= month_start)
        .scalar() or 0.0
    )

    alert_q = db.query(Alert)
    if current_user.role != "admin":
        alert_q = alert_q.filter(Alert.user_id == current_user.id)
    active_alerts = alert_q.filter(Alert.is_resolved == False).count()  # noqa: E712

    return {
        "total_evaluations": int(agg.total or 0),
        "avg_confidence": round(float(agg.avg_conf or 0.0), 1),
        "avg_faithfulness": round(float(agg.avg_faith or 0.0) * 100, 1),
        "avg_hallucination": round(float(agg.avg_hall or 0.0), 1),
        "active_alerts": active_alerts,
        "total_cost_today": round(float(today_cost), 4),
        "total_cost_month": round(float(month_cost), 2),
        "total_cost_all": round(float(agg.total_cost or 0.0), 2),
    }


@router.get("/trend")
def get_trend(
    days: int = Query(30, ge=1, le=90),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    """30-day quality trend — returns confidence, faithfulness, relevancy (0-100 scale)."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    q = db.query(
        func.date(Evaluation.created_at).label("day"),
        func.avg(Evaluation.confidence_score).label("avg_conf"),
        func.avg(Evaluation.faithfulness).label("avg_faith"),
        func.avg(Evaluation.answer_relevancy).label("avg_rel"),
        func.count(Evaluation.id).label("eval_count"),
    ).filter(Evaluation.created_at >= cutoff)

    if current_user.role != "admin":
        q = q.filter(Evaluation.user_id == current_user.id)

    rows = (
        q.group_by(func.date(Evaluation.created_at))
        .order_by(func.date(Evaluation.created_at))
        .all()
    )

    return [
        {
            "date": str(row.day),
            "confidence": round(float(row.avg_conf or 0.0), 1),
            "faithfulness": round(float(row.avg_faith or 0.0) * 100, 1),
            "relevancy": round(float(row.avg_rel or 0.0) * 100, 1),
            "evaluation_count": int(row.eval_count or 0),
        }
        for row in rows
    ]


@router.get("/worst")
def get_worst_answers(
    limit: int = Query(10, ge=1, le=50),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    """Lowest-confidence evaluations for the worst-answers dashboard panel."""
    q = db.query(Evaluation).filter(Evaluation.confidence_score.isnot(None))
    if current_user.role != "admin":
        q = q.filter(Evaluation.user_id == current_user.id)

    rows = q.order_by(Evaluation.confidence_score.asc()).limit(limit).all()

    return [
        {
            "id": r.id,
            "question": r.question,
            "answer": (r.answer or "")[:300],
            "confidence_score": r.confidence_score,
            "faithfulness": r.faithfulness,
            "hallucination_rate": r.hallucination_rate,
            "model_used": r.model_used,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@router.get("/cost/daily")
def get_daily_cost(
    days: int = Query(30, ge=1, le=90),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    """Daily cost per model — powers bar and pie charts in dashboard and cost tracker."""
    cutoff = date.today() - timedelta(days=days)
    q = db.query(
        CostTracking.date,
        CostTracking.model,
        func.sum(CostTracking.cost_usd).label("cost"),
        func.sum(CostTracking.input_tokens + CostTracking.output_tokens).label("tokens"),
    ).filter(CostTracking.date >= cutoff)

    if current_user.role != "admin":
        q = q.filter(CostTracking.user_id == current_user.id)

    rows = (
        q.group_by(CostTracking.date, CostTracking.model)
        .order_by(CostTracking.date)
        .all()
    )

    return [
        {
            "date": str(row.date),
            "cost": round(float(row.cost or 0.0), 6),
            "model": row.model or "unknown",
            "tokens": int(row.tokens or 0),
        }
        for row in rows
    ]


@router.get("/cost/by-document")
def get_cost_by_document(
    days: int = Query(30, ge=1, le=90),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    """Cost aggregated by document name for the cost-by-document bar chart."""
    cutoff = date.today() - timedelta(days=days)

    q = (
        db.query(
            Document.name.label("document"),
            func.sum(CostTracking.cost_usd).label("cost"),
        )
        .join(Document, CostTracking.document_id == Document.id)
        .filter(CostTracking.date >= cutoff)
    )

    if current_user.role != "admin":
        q = q.filter(CostTracking.user_id == current_user.id)

    rows = (
        q.group_by(Document.name)
        .order_by(func.sum(CostTracking.cost_usd).desc())
        .all()
    )

    return [
        {"document": row.document, "cost": round(float(row.cost or 0.0), 6)}
        for row in rows
    ]
