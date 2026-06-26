from dotenv import load_dotenv
load_dotenv(override=True)

from datetime import datetime
from typing import List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.auth.utils import get_current_active_user
from database.connection import get_db
from database.models import ConversationHistory, User

logger = structlog.get_logger()

router = APIRouter(prefix="/history", tags=["Conversation History"])


# ─── Response schemas ──────────────────────────────────────────────────────────

class HistoryItem(BaseModel):
    id: int
    session_id: str
    role: str
    content: str
    evaluation_id: Optional[int] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class SessionSummary(BaseModel):
    session_id: str
    message_count: int
    last_message_at: datetime
    evaluation_count: int


class SessionListResponse(BaseModel):
    total: int
    page: int
    per_page: int
    items: List[SessionSummary]


class SessionMessagesResponse(BaseModel):
    session_id: str
    total: int
    page: int
    per_page: int
    items: List[HistoryItem]


# ─── Routes ────────────────────────────────────────────────────────────────────

@router.get("/", response_model=SessionListResponse)
def list_sessions(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> SessionListResponse:
    """Return distinct sessions with aggregate info, paginated."""
    rows = (
        db.query(
            ConversationHistory.session_id,
            func.count(ConversationHistory.id).label("message_count"),
            func.max(ConversationHistory.created_at).label("last_message_at"),
            func.count(ConversationHistory.evaluation_id).label("eval_count"),
        )
        .filter(ConversationHistory.user_id == current_user.id)
        .group_by(ConversationHistory.session_id)
        .order_by(func.max(ConversationHistory.created_at).desc())
        .all()
    )

    total = len(rows)
    offset = (page - 1) * per_page
    page_rows = rows[offset : offset + per_page]

    items = [
        SessionSummary(
            session_id=row.session_id,
            message_count=row.message_count,
            last_message_at=row.last_message_at,
            evaluation_count=row.eval_count,
        )
        for row in page_rows
    ]

    return SessionListResponse(total=total, page=page, per_page=per_page, items=items)


@router.get("/{session_id}", response_model=SessionMessagesResponse)
def get_session_messages(
    session_id: str,
    page: int = Query(1, ge=1),
    per_page: int = Query(50, ge=1, le=100),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> SessionMessagesResponse:
    base_query = db.query(ConversationHistory).filter(
        ConversationHistory.user_id == current_user.id,
        ConversationHistory.session_id == session_id,
    )

    total = base_query.count()
    if total == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    offset = (page - 1) * per_page
    messages = (
        base_query.order_by(ConversationHistory.created_at.asc())
        .offset(offset)
        .limit(per_page)
        .all()
    )

    return SessionMessagesResponse(
        session_id=session_id,
        total=total,
        page=page,
        per_page=per_page,
        items=[HistoryItem.model_validate(m) for m in messages],
    )


@router.delete("/{session_id}", status_code=status.HTTP_200_OK)
def delete_session(
    session_id: str,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> dict:
    deleted_count = (
        db.query(ConversationHistory)
        .filter(
            ConversationHistory.user_id == current_user.id,
            ConversationHistory.session_id == session_id,
        )
        .delete(synchronize_session="fetch")
    )

    if deleted_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    db.commit()
    logger.info("session_deleted", session_id=session_id, user_id=current_user.id, count=deleted_count)
    return {"detail": f"Deleted {deleted_count} messages from session '{session_id}'"}
