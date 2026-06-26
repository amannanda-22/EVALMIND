from dotenv import load_dotenv
load_dotenv(override=True)

from datetime import datetime, timedelta, timezone
from typing import List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.auth.utils import get_current_active_user, require_admin
from database.connection import get_db
from database.models import Alert, CostTracking, Evaluation, User

logger = structlog.get_logger()

router = APIRouter(prefix="/admin", tags=["Admin"])


# ─── Response schemas ──────────────────────────────────────────────────────────

class AdminStats(BaseModel):
    active_users: int
    total_users: int
    total_evaluations: int
    daily_evaluations: int
    avg_faithfulness: float
    total_cost_usd: float
    monthly_cost_usd: float
    active_alerts: int
    cache_hit_rate: float
    worst_models: List[dict]  # [{model, avg_confidence, eval_count}]


class UserAdminResponse(BaseModel):
    id: int
    email: str
    username: str
    role: str
    is_active: bool
    created_at: datetime
    last_login: Optional[datetime] = None
    eval_count: int
    total_cost: float

    model_config = ConfigDict(from_attributes=True)


class UserListResponse(BaseModel):
    total: int
    page: int
    per_page: int
    items: List[UserAdminResponse]


class CostDaySummary(BaseModel):
    date: str
    total_cost_usd: float
    total_tokens: int
    evaluation_count: int


class CostModelSummary(BaseModel):
    model: str
    total_cost_usd: float
    input_tokens: int
    output_tokens: int
    evaluation_count: int


class CostDocumentSummary(BaseModel):
    document_id: Optional[int]
    total_cost_usd: float
    evaluation_count: int


class CostSummaryResponse(BaseModel):
    by_day: List[CostDaySummary]
    by_model: List[CostModelSummary]
    by_document: List[CostDocumentSummary]
    total_cost_usd: float
    total_tokens: int


class UserRoleUpdate(BaseModel):
    role: str


# ─── Routes ────────────────────────────────────────────────────────────────────

@router.get("/stats", response_model=AdminStats)
def get_admin_stats(
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> AdminStats:
    total_users = db.query(User).count()
    active_users = db.query(User).filter(User.is_active == True).count()
    total_evaluations = db.query(Evaluation).count()

    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    daily_evaluations = (
        db.query(Evaluation).filter(Evaluation.created_at >= today_start).count()
    )

    agg = db.query(
        func.avg(Evaluation.faithfulness).label("avg_faith"),
        func.sum(Evaluation.cost_usd).label("total_cost"),
    ).first()

    month_start = datetime.now(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    monthly_row = db.query(func.sum(Evaluation.cost_usd)).filter(
        Evaluation.created_at >= month_start
    ).scalar()

    active_alerts = db.query(Alert).filter(Alert.is_resolved == False).count()

    # Worst models — lowest avg confidence, at least 1 evaluation
    model_rows = (
        db.query(
            Evaluation.model_used.label("model"),
            func.avg(Evaluation.confidence_score).label("avg_confidence"),
            func.count(Evaluation.id).label("eval_count"),
        )
        .group_by(Evaluation.model_used)
        .order_by(func.avg(Evaluation.confidence_score).asc())
        .limit(5)
        .all()
    )

    worst_models = [
        {
            "model": row.model,
            "avg_confidence": round(float(row.avg_confidence or 0.0), 4),
            "eval_count": row.eval_count,
        }
        for row in model_rows
    ]

    cache_hit_rate = 0.0
    try:
        from cache.redis_cache import get_cache_manager
        cache_mgr = get_cache_manager()
        cache_hit_rate = cache_mgr.get_hit_rate()
    except Exception:
        pass

    # set_active_users for Prometheus
    try:
        from monitoring.prometheus import set_active_users
        set_active_users(active_users)
    except Exception:
        pass

    return AdminStats(
        active_users=active_users,
        total_users=total_users,
        total_evaluations=total_evaluations,
        daily_evaluations=daily_evaluations,
        avg_faithfulness=round(float(agg.avg_faith or 0.0), 4),
        total_cost_usd=round(float(agg.total_cost or 0.0), 6),
        monthly_cost_usd=round(float(monthly_row or 0.0), 6),
        active_alerts=active_alerts,
        cache_hit_rate=cache_hit_rate,
        worst_models=worst_models,
    )


@router.get("/users", response_model=UserListResponse)
def list_users(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> UserListResponse:
    total = db.query(User).count()
    offset = (page - 1) * per_page

    users = (
        db.query(User)
        .order_by(User.created_at.desc())
        .offset(offset)
        .limit(per_page)
        .all()
    )

    items: List[UserAdminResponse] = []
    for user in users:
        eval_agg = (
            db.query(
                func.count(Evaluation.id).label("eval_count"),
                func.sum(Evaluation.cost_usd).label("total_cost"),
            )
            .filter(Evaluation.user_id == user.id)
            .first()
        )
        items.append(
            UserAdminResponse(
                id=user.id,
                email=user.email,
                username=user.username,
                role=user.role,
                is_active=user.is_active,
                created_at=user.created_at,
                last_login=user.last_login,
                eval_count=int(eval_agg.eval_count or 0),
                total_cost=round(float(eval_agg.total_cost or 0.0), 6),
            )
        )

    return UserListResponse(total=total, page=page, per_page=per_page, items=items)


@router.put("/users/{user_id}/role", response_model=dict)
def change_user_role(
    user_id: int,
    payload: UserRoleUpdate,
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict:
    role = payload.role
    if role not in ("admin", "user", "viewer"):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid role")
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    if user.id == _admin.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot change your own role",
        )

    old_role = user.role
    user.role = role
    db.commit()

    logger.info("user_role_changed", user_id=user_id, old_role=old_role, new_role=role, admin_id=_admin.id)
    return {"detail": f"User {user_id} role changed from '{old_role}' to '{role}'"}


@router.put("/users/{user_id}/deactivate", response_model=dict)
def deactivate_user(
    user_id: int,
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict:
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    if user.id == _admin.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot deactivate your own account",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User is already deactivated",
        )

    user.is_active = False
    db.commit()

    logger.info("user_deactivated", user_id=user_id, admin_id=_admin.id)
    return {"detail": f"User {user_id} has been deactivated"}


@router.get("/cost/summary", response_model=CostSummaryResponse)
def get_cost_summary(
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> CostSummaryResponse:
    cutoff = datetime.now(timezone.utc) - timedelta(days=30)

    # By day
    day_rows = (
        db.query(
            func.date(CostTracking.date).label("day"),
            func.sum(CostTracking.cost_usd).label("total_cost"),
            func.sum(CostTracking.input_tokens + CostTracking.output_tokens).label("total_tokens"),
            func.count(CostTracking.id).label("eval_count"),
        )
        .filter(CostTracking.date >= cutoff.date())
        .group_by(func.date(CostTracking.date))
        .order_by(func.date(CostTracking.date))
        .all()
    )
    by_day = [
        CostDaySummary(
            date=str(row.day),
            total_cost_usd=round(float(row.total_cost or 0.0), 6),
            total_tokens=int(row.total_tokens or 0),
            evaluation_count=int(row.eval_count or 0),
        )
        for row in day_rows
    ]

    # By model
    model_rows = (
        db.query(
            CostTracking.model,
            func.sum(CostTracking.cost_usd).label("total_cost"),
            func.sum(CostTracking.input_tokens).label("input_tokens"),
            func.sum(CostTracking.output_tokens).label("output_tokens"),
            func.count(CostTracking.id).label("eval_count"),
        )
        .filter(CostTracking.date >= cutoff.date())
        .group_by(CostTracking.model)
        .order_by(func.sum(CostTracking.cost_usd).desc())
        .all()
    )
    by_model = [
        CostModelSummary(
            model=row.model,
            total_cost_usd=round(float(row.total_cost or 0.0), 6),
            input_tokens=int(row.input_tokens or 0),
            output_tokens=int(row.output_tokens or 0),
            evaluation_count=int(row.eval_count or 0),
        )
        for row in model_rows
    ]

    # By document
    doc_rows = (
        db.query(
            CostTracking.document_id,
            func.sum(CostTracking.cost_usd).label("total_cost"),
            func.count(CostTracking.id).label("eval_count"),
        )
        .filter(CostTracking.date >= cutoff.date())
        .group_by(CostTracking.document_id)
        .order_by(func.sum(CostTracking.cost_usd).desc())
        .all()
    )
    by_document = [
        CostDocumentSummary(
            document_id=row.document_id,
            total_cost_usd=round(float(row.total_cost or 0.0), 6),
            evaluation_count=int(row.eval_count or 0),
        )
        for row in doc_rows
    ]

    total_cost = sum(d.total_cost_usd for d in by_day)
    total_tokens = sum(d.total_tokens for d in by_day)

    return CostSummaryResponse(
        by_day=by_day,
        by_model=by_model,
        by_document=by_document,
        total_cost_usd=round(total_cost, 6),
        total_tokens=total_tokens,
    )


@router.get("/model-performance")
def get_model_performance(
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list:
    """Per-model quality stats for the admin model performance table."""
    rows = (
        db.query(
            Evaluation.model_used.label("model"),
            func.avg(Evaluation.confidence_score).label("avg_confidence"),
            func.avg(Evaluation.faithfulness).label("avg_faithfulness"),
            func.count(Evaluation.id).label("total_evals"),
            func.avg(Evaluation.hallucination_rate).label("avg_hallucination"),
        )
        .group_by(Evaluation.model_used)
        .order_by(func.avg(Evaluation.confidence_score).desc())
        .all()
    )

    return [
        {
            "model": row.model,
            "avg_confidence": round(float(row.avg_confidence or 0.0), 1),
            "avg_faithfulness": round(float(row.avg_faithfulness or 0.0), 3),
            "total_evals": int(row.total_evals or 0),
            "avg_hallucination": round(float(row.avg_hallucination or 0.0), 2),
        }
        for row in rows
    ]


@router.get("/health")
def get_system_health(
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict:
    """System component health status for the admin health panel."""
    results = {}

    # Database
    try:
        db.execute(__import__("sqlalchemy").text("SELECT 1"))
        results["database"] = "ok"
    except Exception:
        results["database"] = "error"

    # Redis
    try:
        from cache.redis_cache import get_cache_manager
        cm = get_cache_manager()
        results["redis"] = "ok" if cm.health_check() else "fallback"
    except Exception:
        results["redis"] = "unavailable"

    # Prometheus
    try:
        import prometheus_client  # noqa: F401
        from config.settings import get_settings
        results["prometheus"] = "ok" if get_settings().PROMETHEUS_ENABLED else "disabled"
    except ImportError:
        results["prometheus"] = "not_installed"

    results["api"] = "ok"

    return results
