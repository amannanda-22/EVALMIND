from dotenv import load_dotenv
load_dotenv(override=True)

from datetime import datetime, timezone
from typing import List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from api.auth.utils import get_current_active_user, require_admin
from database.connection import get_db
from database.models import Alert, User

logger = structlog.get_logger()

router = APIRouter(prefix="/alerts", tags=["Alerts"])


# ─── Response schemas ──────────────────────────────────────────────────────────

class AlertResponse(BaseModel):
    id: int
    evaluation_id: Optional[int] = None
    user_id: Optional[int] = None
    alert_type: str
    severity: str
    message: str
    is_resolved: bool
    created_at: datetime
    resolved_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class AlertsListResponse(BaseModel):
    total: int
    page: int
    per_page: int
    items: List[AlertResponse]


# ─── Routes ────────────────────────────────────────────────────────────────────

@router.get("/", response_model=AlertsListResponse)
def list_alerts(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    is_resolved: Optional[bool] = Query(None),
    severity: Optional[str] = Query(None),
    alert_type: Optional[str] = Query(None),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> AlertsListResponse:
    query = db.query(Alert)

    if current_user.role != "admin":
        query = query.filter(Alert.user_id == current_user.id)

    if is_resolved is not None:
        query = query.filter(Alert.is_resolved == is_resolved)
    if severity:
        query = query.filter(Alert.severity == severity)
    if alert_type:
        query = query.filter(Alert.alert_type == alert_type)

    total = query.count()
    offset = (page - 1) * per_page
    items = (
        query.order_by(Alert.created_at.desc())
        .offset(offset)
        .limit(per_page)
        .all()
    )

    return AlertsListResponse(
        total=total,
        page=page,
        per_page=per_page,
        items=[AlertResponse.model_validate(a) for a in items],
    )


@router.get("/{alert_id}", response_model=AlertResponse)
def get_alert(
    alert_id: int,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> AlertResponse:
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found")

    if current_user.role != "admin" and alert.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    return AlertResponse.model_validate(alert)


@router.put("/{alert_id}/resolve", response_model=AlertResponse)
def resolve_alert(
    alert_id: int,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> AlertResponse:
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found")

    if current_user.role != "admin" and alert.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    if alert.is_resolved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Alert is already resolved",
        )

    alert.is_resolved = True
    alert.resolved_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(alert)

    logger.info("alert_resolved", alert_id=alert_id, user_id=current_user.id)
    return AlertResponse.model_validate(alert)


@router.post("/resolve-all", status_code=status.HTTP_200_OK)
def resolve_all_alerts(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> dict:
    """Mark all unresolved alerts as resolved for the current user (or all if admin)."""
    q = db.query(Alert).filter(Alert.is_resolved == False)  # noqa: E712
    if current_user.role != "admin":
        q = q.filter(Alert.user_id == current_user.id)

    now = datetime.now(timezone.utc)
    count = q.update({"is_resolved": True, "resolved_at": now}, synchronize_session="fetch")
    db.commit()

    logger.info("alerts_bulk_resolved", count=count, user_id=current_user.id)
    return {"detail": f"Resolved {count} alert(s)"}


@router.delete("/{alert_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_alert(
    alert_id: int,
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> None:
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found")

    db.delete(alert)
    db.commit()

    logger.info("alert_deleted", alert_id=alert_id, admin_id=_admin.id)
