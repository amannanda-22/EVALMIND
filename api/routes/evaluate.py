from dotenv import load_dotenv
load_dotenv(override=True)

import json
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, field_validator
from sqlalchemy.orm import Session

from api.auth.utils import get_current_active_user
from config.settings import get_settings
from database.connection import get_db
from database.models import Alert, ConversationHistory, Document, Evaluation, User

logger = structlog.get_logger()
settings = get_settings()

router = APIRouter(prefix="/evaluate", tags=["Evaluation"])


# ─── Request / Response schemas ────────────────────────────────────────────────

class EvaluationRequest(BaseModel):
    question: str
    answer: str
    context_chunks: List[str]
    ground_truth: Optional[str] = None
    document_id: Optional[int] = None
    model_used: str = "gemini-2.5-flash"
    session_id: Optional[str] = None

    @field_validator("question")
    @classmethod
    def question_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be empty")
        return v

    @field_validator("answer")
    @classmethod
    def answer_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("answer must not be empty")
        return v

    @field_validator("context_chunks")
    @classmethod
    def chunks_not_empty(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("context_chunks must contain at least one item")
        return v


class BatchEvaluationRequest(BaseModel):
    evaluations: List[EvaluationRequest]

    @field_validator("evaluations")
    @classmethod
    def max_ten(cls, v: List[EvaluationRequest]) -> List[EvaluationRequest]:
        if len(v) > 10:
            raise ValueError("Batch size cannot exceed 10 evaluations")
        return v


class ClaimVerdict(BaseModel):
    claim: str
    verdict: str  # SUPPORTED | UNSUPPORTED | UNCERTAIN
    evidence: str


class EvaluationResponse(BaseModel):
    id: int
    question: str
    answer: str
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    accuracy_score: Optional[float] = None
    completeness_score: Optional[float] = None
    clarity_score: Optional[float] = None
    citation_quality_score: Optional[float] = None
    judge_explanation: Optional[str] = None
    hallucination_rate: Optional[float] = None
    hallucination_claims: Optional[List[ClaimVerdict]] = None
    confidence_score: Optional[float] = None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class BatchEvaluationResponse(BaseModel):
    total: int
    successful: int
    failed: int
    results: List[EvaluationResponse]


class EvaluationListItem(BaseModel):
    id: int
    question: str
    answer: str
    confidence_score: Optional[float] = None
    faithfulness: Optional[float] = None
    hallucination_rate: Optional[float] = None
    model_used: str
    document_name: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class EvaluationListResponse(BaseModel):
    total: int
    items: List[EvaluationListItem]


# ─── Internal helpers ──────────────────────────────────────────────────────────

def _check_and_create_alerts(
    db: Session,
    evaluation: Evaluation,
    user_id: int,
) -> None:
    """Create alerts when metrics fall below configured thresholds."""
    alerts_to_add = []

    if (
        evaluation.faithfulness is not None
        and evaluation.faithfulness < settings.FAITHFULNESS_THRESHOLD
    ):
        alerts_to_add.append(
            Alert(
                evaluation_id=evaluation.id,
                user_id=user_id,
                alert_type="low_faithfulness",
                severity="warning",
                message=(
                    f"Faithfulness score {evaluation.faithfulness:.3f} is below "
                    f"threshold {settings.FAITHFULNESS_THRESHOLD}"
                ),
            )
        )

    if (
        evaluation.answer_relevancy is not None
        and evaluation.answer_relevancy < settings.RELEVANCY_THRESHOLD
    ):
        alerts_to_add.append(
            Alert(
                evaluation_id=evaluation.id,
                user_id=user_id,
                alert_type="low_relevancy",
                severity="warning",
                message=(
                    f"Answer relevancy {evaluation.answer_relevancy:.3f} is below "
                    f"threshold {settings.RELEVANCY_THRESHOLD}"
                ),
            )
        )

    if (
        evaluation.confidence_score is not None
        and evaluation.confidence_score < settings.CONFIDENCE_THRESHOLD
    ):
        severity = "critical" if evaluation.confidence_score < settings.CONFIDENCE_THRESHOLD * 0.7 else "warning"
        alerts_to_add.append(
            Alert(
                evaluation_id=evaluation.id,
                user_id=user_id,
                alert_type="low_confidence",
                severity=severity,
                message=(
                    f"Confidence score {evaluation.confidence_score:.1f} is below "
                    f"threshold {settings.CONFIDENCE_THRESHOLD}"
                ),
            )
        )

    if evaluation.hallucination_rate is not None and evaluation.hallucination_rate > 30.0:
        alerts_to_add.append(
            Alert(
                evaluation_id=evaluation.id,
                user_id=user_id,
                alert_type="high_hallucination",
                severity="critical",
                message=f"Hallucination rate {evaluation.hallucination_rate:.1f}% exceeds 30%",
            )
        )

    for alert in alerts_to_add:
        db.add(alert)

    if alerts_to_add:
        db.commit()


def _update_document_stats(db: Session, document_id: int) -> None:
    """Recompute and persist document-level aggregate stats."""
    from sqlalchemy import func

    row = (
        db.query(
            func.count(Evaluation.id).label("total"),
            func.avg(Evaluation.confidence_score).label("avg_conf"),
        )
        .filter(Evaluation.document_id == document_id)
        .first()
    )
    doc = db.query(Document).filter(Document.id == document_id).first()
    if doc and row:
        doc.total_evaluations = row.total or 0
        doc.avg_confidence = float(row.avg_conf or 0.0)
        doc.updated_at = datetime.now(timezone.utc)
        db.commit()


def _build_evaluation_response(evaluation: Evaluation) -> EvaluationResponse:
    """Convert ORM object to response schema, parsing hallucination JSON."""
    claims: Optional[List[ClaimVerdict]] = None
    if evaluation.hallucination_details:
        try:
            raw = json.loads(evaluation.hallucination_details)
            if isinstance(raw, list):
                claims = [ClaimVerdict(**item) for item in raw]
        except Exception:
            pass

    return EvaluationResponse(
        id=evaluation.id,
        question=evaluation.question,
        answer=evaluation.answer,
        faithfulness=evaluation.faithfulness,
        answer_relevancy=evaluation.answer_relevancy,
        context_precision=evaluation.context_precision,
        context_recall=evaluation.context_recall,
        accuracy_score=evaluation.accuracy_score,
        completeness_score=evaluation.completeness_score,
        clarity_score=evaluation.clarity_score,
        citation_quality_score=evaluation.citation_quality_score,
        judge_explanation=evaluation.judge_explanation,
        hallucination_rate=evaluation.hallucination_rate,
        hallucination_claims=claims,
        confidence_score=evaluation.confidence_score,
        input_tokens=evaluation.input_tokens,
        output_tokens=evaluation.output_tokens,
        cost_usd=evaluation.cost_usd,
        created_at=evaluation.created_at,
    )


async def _run_full_evaluation(
    request: EvaluationRequest,
    user: User,
    db: Session,
) -> Evaluation:
    """
    Orchestrates the full evaluation pipeline:
      1. Semantic cache check
      2. RAGAS evaluation
      3. LLM Judge
      4. Hallucination detection
      5. Confidence scoring
      6. Persist to DB
      7. Threshold alerts
      8. Conversation history
      9. Document stats
     10. Cost recording
     11. Cache store
    """
    import hashlib
    from cache.redis_cache import get_cache_manager
    from evaluator.confidence_scorer import get_confidence_scorer
    from evaluator.core_evaluator import get_evaluator
    from evaluator.hallucination_detector import get_hallucination_detector
    from evaluator.llm_judge import get_llm_judge
    from monitoring.prometheus import record_cost, record_evaluation
    from tracker.cost_tracker import get_cost_tracker

    cache = get_cache_manager()
    evaluator = get_evaluator()
    judge = get_llm_judge()
    hallucination_detector = get_hallucination_detector()
    confidence_scorer = get_confidence_scorer()
    cost_tracker = get_cost_tracker()

    # 1. Semantic cache check (synchronous — CacheManager is not async)
    cache_key_raw = request.question + request.answer + json.dumps(sorted(request.context_chunks))
    cache_key = "eval:" + hashlib.sha256(cache_key_raw.encode()).hexdigest()
    cached = cache.get(cache_key)
    if cached:
        logger.info("cache_hit", cache_key=cache_key)
        try:
            cached_data = json.loads(cached)
            cached_eval = db.query(Evaluation).filter(Evaluation.id == cached_data.get("id")).first()
            if cached_eval:
                return cached_eval
        except Exception:
            pass

    # 2. RAGAS evaluation — returns dict
    total_input_tokens = 0
    total_output_tokens = 0

    ragas_result: dict = {}
    try:
        ragas_result = await evaluator.evaluate(
            question=request.question,
            answer=request.answer,
            context_chunks=request.context_chunks,
            ground_truth=request.ground_truth,
        )
        total_input_tokens += ragas_result.get("input_tokens", 0)
        total_output_tokens += ragas_result.get("output_tokens", 0)
    except Exception as exc:
        logger.error("ragas_evaluation_failed", error=str(exc))

    # 3. LLM Judge — returns dict; no ground_truth param
    judge_result: dict = {}
    try:
        judge_result = await judge.judge(
            question=request.question,
            answer=request.answer,
            context_chunks=request.context_chunks,
        )
        total_input_tokens += judge_result.get("input_tokens", 0)
        total_output_tokens += judge_result.get("output_tokens", 0)
    except Exception as exc:
        logger.error("llm_judge_failed", error=str(exc))

    # 4. Hallucination detection — returns dict; signature: detect(answer, context_chunks)
    hallucination_result: dict = {}
    try:
        hallucination_result = await hallucination_detector.detect(
            answer=request.answer,
            context_chunks=request.context_chunks,
        )
    except Exception as exc:
        logger.error("hallucination_detection_failed", error=str(exc))

    # 5. Confidence score — calculate takes (ragas_result, judge_result, hallucination_result) dicts
    confidence: Optional[float] = None
    try:
        confidence = confidence_scorer.calculate(
            ragas_result=ragas_result,
            judge_result=judge_result,
            hallucination_result=hallucination_result,
        )
    except Exception as exc:
        logger.error("confidence_scoring_failed", error=str(exc))

    # 6. Persist to DB
    # Compute USD cost via cost_tracker (no cost_usd in record_cost signature)
    total_cost = cost_tracker.calculate_cost(
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        model=request.model_used,
    )

    # Serialize hallucination claims for DB storage
    hallucination_details_json: Optional[str] = hallucination_result.get("details_json")

    evaluation = Evaluation(
        user_id=user.id,
        document_id=request.document_id,
        question=request.question,
        answer=request.answer,
        context_chunks=json.dumps(request.context_chunks),
        ground_truth=request.ground_truth,
        model_used=request.model_used,
        faithfulness=ragas_result.get("faithfulness"),
        answer_relevancy=ragas_result.get("answer_relevancy"),
        context_precision=ragas_result.get("context_precision"),
        context_recall=ragas_result.get("context_recall"),
        accuracy_score=judge_result.get("accuracy_score"),
        completeness_score=judge_result.get("completeness_score"),
        clarity_score=judge_result.get("clarity_score"),
        citation_quality_score=judge_result.get("citation_quality_score"),
        judge_explanation=judge_result.get("explanation"),
        hallucination_rate=hallucination_result.get("hallucination_rate"),
        hallucination_details=hallucination_details_json,
        confidence_score=confidence,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        cost_usd=total_cost,
    )
    db.add(evaluation)
    db.commit()
    db.refresh(evaluation)

    logger.info(
        "evaluation_stored",
        evaluation_id=evaluation.id,
        user_id=user.id,
        confidence=confidence,
    )

    # 7. Threshold alerts
    _check_and_create_alerts(db, evaluation, user.id)

    # 8. Conversation history
    if request.session_id:
        db.add(
            ConversationHistory(
                user_id=user.id,
                session_id=request.session_id,
                role="user",
                content=request.question,
                evaluation_id=evaluation.id,
            )
        )
        db.add(
            ConversationHistory(
                user_id=user.id,
                session_id=request.session_id,
                role="assistant",
                content=request.answer,
                evaluation_id=evaluation.id,
            )
        )
        db.commit()

    # 9. Document stats
    if request.document_id:
        try:
            _update_document_stats(db, request.document_id)
        except Exception as exc:
            logger.warning("document_stats_update_failed", error=str(exc))

    # 10. Cost recording — record_cost takes (db, input_tokens, output_tokens, model, ...)
    try:
        await cost_tracker.record_cost(
            db=db,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            model=request.model_used,
            document_id=request.document_id,
            user_id=user.id,
        )
    except Exception as exc:
        logger.warning("cost_recording_failed", error=str(exc))

    # Prometheus — record_evaluation(duration, confidence, status) / record_cost(cost_usd)
    try:
        record_evaluation(duration=0.0, confidence=confidence or 0.0, status="success")
        record_cost(cost_usd=total_cost)
    except Exception:
        pass

    # 11. Cache result (synchronous set)
    try:
        cache.set(
            cache_key,
            json.dumps({"id": evaluation.id}),
            ttl=settings.CACHE_TTL_SECONDS,
        )
    except Exception:
        pass

    return evaluation


# ─── Routes ────────────────────────────────────────────────────────────────────

@router.get("/", response_model=EvaluationListResponse)
def list_evaluations(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    model_used: Optional[str] = Query(None),
    document_name: Optional[str] = Query(None),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> EvaluationListResponse:
    """Paginated list of evaluations with optional filters."""
    from sqlalchemy.orm import joinedload

    q = db.query(Evaluation).options(joinedload(Evaluation.document))

    if current_user.role != "admin":
        q = q.filter(Evaluation.user_id == current_user.id)

    if date_from:
        try:
            q = q.filter(Evaluation.created_at >= datetime.strptime(date_from, "%Y-%m-%d"))
        except ValueError:
            pass
    if date_to:
        try:
            q = q.filter(Evaluation.created_at < datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1))
        except ValueError:
            pass
    if model_used:
        q = q.filter(Evaluation.model_used == model_used)
    if document_name:
        doc_sq = db.query(Document.id).filter(Document.name == document_name).scalar_subquery()
        q = q.filter(Evaluation.document_id == doc_sq)

    total = q.count()
    rows = q.order_by(Evaluation.created_at.desc()).offset(offset).limit(limit).all()

    items = [
        EvaluationListItem(
            id=r.id,
            question=r.question,
            answer=(r.answer or "")[:300],
            confidence_score=r.confidence_score,
            faithfulness=r.faithfulness,
            hallucination_rate=r.hallucination_rate,
            model_used=r.model_used,
            document_name=r.document.name if r.document else None,
            created_at=r.created_at,
        )
        for r in rows
    ]

    return EvaluationListResponse(total=total, items=items)


@router.post("/", response_model=EvaluationResponse, status_code=status.HTTP_201_CREATED)
async def single_evaluate(
    payload: EvaluationRequest,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> EvaluationResponse:
    try:
        evaluation = await _run_full_evaluation(payload, current_user, db)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("evaluation_pipeline_error", error=str(exc), user_id=current_user.id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evaluation pipeline failed: {str(exc)}",
        )

    return _build_evaluation_response(evaluation)


@router.post("/batch", response_model=BatchEvaluationResponse, status_code=status.HTTP_200_OK)
async def batch_evaluate(
    payload: BatchEvaluationRequest,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> BatchEvaluationResponse:
    results: List[EvaluationResponse] = []
    failed = 0

    for item in payload.evaluations:
        try:
            evaluation = await _run_full_evaluation(item, current_user, db)
            results.append(_build_evaluation_response(evaluation))
        except Exception as exc:
            logger.error(
                "batch_item_failed",
                question=item.question[:80],
                error=str(exc),
                user_id=current_user.id,
            )
            failed += 1

    return BatchEvaluationResponse(
        total=len(payload.evaluations),
        successful=len(results),
        failed=failed,
        results=results,
    )
