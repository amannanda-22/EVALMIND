from dotenv import load_dotenv
load_dotenv(override=True)

from datetime import datetime, timedelta, timezone
from typing import List, Optional

import structlog
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.auth.utils import get_current_active_user
from database.connection import get_db
from database.models import Alert, Document, Evaluation, User

logger = structlog.get_logger()

router = APIRouter(prefix="/metrics", tags=["Metrics"])


# ─── Response schemas ──────────────────────────────────────────────────────────

class MetricsSummary(BaseModel):
    total_evaluations: int
    avg_confidence: float
    avg_faithfulness: float
    avg_relevancy: float
    avg_hallucination_rate: float
    total_cost_usd: float
    total_tokens: int
    active_alerts: int
    cache_hit_rate: float


class TrendPoint(BaseModel):
    date: str  # YYYY-MM-DD
    avg_confidence: float
    avg_faithfulness: float
    avg_relevancy: float
    evaluation_count: int
    total_cost: float


class WorstAnswer(BaseModel):
    id: int
    question: str
    answer: str
    confidence_score: float
    faithfulness: Optional[float] = None
    hallucination_rate: Optional[float] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentStats(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    total_evaluations: int
    avg_confidence: float
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ─── Routes ────────────────────────────────────────────────────────────────────

@router.get("/summary", response_model=MetricsSummary)
def get_summary(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> MetricsSummary:
    query = db.query(Evaluation)
    alert_query = db.query(Alert)

    if current_user.role != "admin":
        query = query.filter(Evaluation.user_id == current_user.id)
        alert_query = alert_query.filter(Alert.user_id == current_user.id)

    row = query.with_entities(
        func.count(Evaluation.id).label("total"),
        func.avg(Evaluation.confidence_score).label("avg_conf"),
        func.avg(Evaluation.faithfulness).label("avg_faith"),
        func.avg(Evaluation.answer_relevancy).label("avg_rel"),
        func.avg(Evaluation.hallucination_rate).label("avg_hall"),
        func.sum(Evaluation.cost_usd).label("total_cost"),
        func.sum(Evaluation.input_tokens + Evaluation.output_tokens).label("total_tokens"),
    ).first()

    active_alerts = alert_query.filter(Alert.is_resolved == False).count()

    # Cache hit rate — CacheManager.get_hit_rate() is synchronous
    cache_hit_rate = 0.0
    try:
        from cache.redis_cache import get_cache_manager
        cache_mgr = get_cache_manager()
        cache_hit_rate = cache_mgr.get_hit_rate()
    except Exception:
        pass

    return MetricsSummary(
        total_evaluations=row.total or 0,
        avg_confidence=round(float(row.avg_conf or 0.0), 4),
        avg_faithfulness=round(float(row.avg_faith or 0.0), 4),
        avg_relevancy=round(float(row.avg_rel or 0.0), 4),
        avg_hallucination_rate=round(float(row.avg_hall or 0.0), 4),
        total_cost_usd=round(float(row.total_cost or 0.0), 6),
        total_tokens=int(row.total_tokens or 0),
        active_alerts=active_alerts,
        cache_hit_rate=cache_hit_rate,
    )


@router.get("/trends", response_model=List[TrendPoint])
def get_trends(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> List[TrendPoint]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=30)

    query = db.query(
        func.date(Evaluation.created_at).label("day"),
        func.avg(Evaluation.confidence_score).label("avg_conf"),
        func.avg(Evaluation.faithfulness).label("avg_faith"),
        func.avg(Evaluation.answer_relevancy).label("avg_rel"),
        func.count(Evaluation.id).label("eval_count"),
        func.sum(Evaluation.cost_usd).label("total_cost"),
    ).filter(Evaluation.created_at >= cutoff)

    if current_user.role != "admin":
        query = query.filter(Evaluation.user_id == current_user.id)

    rows = (
        query.group_by(func.date(Evaluation.created_at))
        .order_by(func.date(Evaluation.created_at))
        .all()
    )

    return [
        TrendPoint(
            date=str(row.day),
            avg_confidence=round(float(row.avg_conf or 0.0), 4),
            avg_faithfulness=round(float(row.avg_faith or 0.0), 4),
            avg_relevancy=round(float(row.avg_rel or 0.0), 4),
            evaluation_count=int(row.eval_count or 0),
            total_cost=round(float(row.total_cost or 0.0), 6),
        )
        for row in rows
    ]


@router.get("/worst", response_model=List[WorstAnswer])
def get_worst_answers(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    min_score: Optional[float] = Query(None, ge=0.0, le=100.0),
    max_score: Optional[float] = Query(None, ge=0.0, le=100.0),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> List[WorstAnswer]:
    query = db.query(Evaluation).filter(Evaluation.confidence_score.isnot(None))

    if current_user.role != "admin":
        query = query.filter(Evaluation.user_id == current_user.id)

    if min_score is not None:
        query = query.filter(Evaluation.confidence_score >= min_score)
    if max_score is not None:
        query = query.filter(Evaluation.confidence_score <= max_score)

    offset = (page - 1) * per_page
    rows = (
        query.order_by(Evaluation.confidence_score.asc())
        .offset(offset)
        .limit(per_page)
        .all()
    )

    return [
        WorstAnswer(
            id=row.id,
            question=row.question,
            answer=row.answer,
            confidence_score=row.confidence_score,
            faithfulness=row.faithfulness,
            hallucination_rate=row.hallucination_rate,
            created_at=row.created_at,
        )
        for row in rows
    ]


@router.get("/documents", response_model=List[DocumentStats])
def get_document_stats(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> List[DocumentStats]:
    offset = (page - 1) * per_page

    if current_user.role == "admin":
        rows = (
            db.query(Document)
            .order_by(Document.total_evaluations.desc())
            .offset(offset)
            .limit(per_page)
            .all()
        )
    else:
        # Users only see documents they have evaluations for
        doc_ids_subq = (
            db.query(Evaluation.document_id)
            .filter(
                Evaluation.user_id == current_user.id,
                Evaluation.document_id.isnot(None),
            )
            .distinct()
            .subquery()
        )
        rows = (
            db.query(Document)
            .filter(Document.id.in_(doc_ids_subq))
            .order_by(Document.total_evaluations.desc())
            .offset(offset)
            .limit(per_page)
            .all()
        )

    return [
        DocumentStats(
            id=doc.id,
            name=doc.name,
            description=doc.description,
            total_evaluations=doc.total_evaluations,
            avg_confidence=doc.avg_confidence,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )
        for doc in rows
    ]
