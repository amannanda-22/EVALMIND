from dotenv import load_dotenv
load_dotenv(override=True)

from datetime import date, datetime, timedelta
from typing import Optional, List, Dict, Any

import structlog
from sqlalchemy.orm import Session

logger = structlog.get_logger()

_cost_tracker_instance: Optional["CostTracker"] = None


class CostTracker:
    """
    Tracks token usage and USD costs per LLM API call.
    Persists records to the CostTracking table and provides
    aggregation queries for dashboards and billing summaries.
    """

    # ------------------------------------------------------------------
    # Cost calculation
    # ------------------------------------------------------------------

    def calculate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        model: Optional[str] = None,
    ) -> float:
        """
        Returns the USD cost for the given token counts.
        Uses per-million-token rates from settings.
        """
        try:
            from config.settings import get_settings
            settings = get_settings()
            input_cost = (input_tokens / 1_000_000) * settings.GEMINI_INPUT_COST_PER_1M
            output_cost = (output_tokens / 1_000_000) * settings.GEMINI_OUTPUT_COST_PER_1M
            total = round(input_cost + output_cost, 8)
            return total
        except Exception as exc:
            logger.error("cost_tracker.calculate_cost_error", error=str(exc))
            return 0.0

    # ------------------------------------------------------------------
    # DB record creation
    # ------------------------------------------------------------------

    async def record_cost(
        self,
        db: Session,
        input_tokens: int,
        output_tokens: int,
        model: str,
        document_id: Optional[int] = None,
        user_id: Optional[int] = None,
    ):
        """
        Creates a CostTracking DB record for today's date and returns it.
        """
        try:
            from database.models import CostTracking

            cost_usd = self.calculate_cost(input_tokens, output_tokens, model)

            record = CostTracking(
                user_id=user_id,
                document_id=document_id,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
                date=date.today(),
            )
            db.add(record)
            db.commit()
            db.refresh(record)
            logger.info(
                "cost_tracker.record_created",
                cost_usd=cost_usd,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=model,
            )
            return record
        except Exception as exc:
            logger.error("cost_tracker.record_cost_error", error=str(exc))
            try:
                db.rollback()
            except Exception:
                pass
            return None

    # ------------------------------------------------------------------
    # Aggregation queries
    # ------------------------------------------------------------------

    async def get_daily_summary(
        self,
        db: Session,
        days: int = 30,
    ) -> List[Dict[str, Any]]:
        """
        Returns daily aggregated cost/token data for the last `days` days.
        Each entry: {date, total_cost, input_tokens, output_tokens}
        """
        try:
            from sqlalchemy import func, cast, Date
            from database.models import CostTracking

            cutoff = date.today() - timedelta(days=days)

            rows = (
                db.query(
                    CostTracking.date,
                    func.sum(CostTracking.cost_usd).label("total_cost"),
                    func.sum(CostTracking.input_tokens).label("input_tokens"),
                    func.sum(CostTracking.output_tokens).label("output_tokens"),
                )
                .filter(CostTracking.date >= cutoff)
                .group_by(CostTracking.date)
                .order_by(CostTracking.date.asc())
                .all()
            )

            return [
                {
                    "date": str(row.date),
                    "total_cost": round(float(row.total_cost or 0), 6),
                    "input_tokens": int(row.input_tokens or 0),
                    "output_tokens": int(row.output_tokens or 0),
                }
                for row in rows
            ]
        except Exception as exc:
            logger.error("cost_tracker.get_daily_summary_error", error=str(exc))
            return []

    async def get_monthly_total(self, db: Session) -> float:
        """
        Returns the total USD cost for the current calendar month.
        """
        try:
            from sqlalchemy import func
            from database.models import CostTracking

            today = date.today()
            month_start = date(today.year, today.month, 1)

            result = (
                db.query(func.sum(CostTracking.cost_usd))
                .filter(CostTracking.date >= month_start)
                .scalar()
            )
            return round(float(result or 0), 6)
        except Exception as exc:
            logger.error("cost_tracker.get_monthly_total_error", error=str(exc))
            return 0.0

    async def get_document_breakdown(self, db: Session) -> List[Dict[str, Any]]:
        """
        Returns per-document cost and evaluation count.
        Each entry: {document_id, document_name, total_cost, total_evals}
        """
        try:
            from sqlalchemy import func
            from database.models import CostTracking, Document

            rows = (
                db.query(
                    CostTracking.document_id,
                    Document.name.label("document_name"),
                    func.sum(CostTracking.cost_usd).label("total_cost"),
                    func.count(CostTracking.id).label("total_evals"),
                )
                .outerjoin(Document, CostTracking.document_id == Document.id)
                .filter(CostTracking.document_id.isnot(None))
                .group_by(CostTracking.document_id, Document.name)
                .order_by(func.sum(CostTracking.cost_usd).desc())
                .all()
            )

            return [
                {
                    "document_id": row.document_id,
                    "document_name": row.document_name or f"Document {row.document_id}",
                    "total_cost": round(float(row.total_cost or 0), 6),
                    "total_evals": int(row.total_evals or 0),
                }
                for row in rows
            ]
        except Exception as exc:
            logger.error("cost_tracker.get_document_breakdown_error", error=str(exc))
            return []


# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------

def get_cost_tracker() -> CostTracker:
    global _cost_tracker_instance
    if _cost_tracker_instance is None:
        _cost_tracker_instance = CostTracker()
    return _cost_tracker_instance
