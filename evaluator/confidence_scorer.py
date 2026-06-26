from dotenv import load_dotenv
load_dotenv(override=True)

from typing import Optional, Dict, Any

import structlog

logger = structlog.get_logger()

_confidence_scorer_instance: Optional["ConfidenceScorer"] = None


class ConfidenceScorer:
    """
    Composite confidence scoring using a weighted combination of RAGAS metrics,
    LLM judge scores, and hallucination detection results.

    Weight breakdown (must sum to 1.0):
        faithfulness     : 0.30
        hallucination    : 0.25
        retriever        : 0.15
        judge            : 0.20
        relevancy        : 0.10
    """

    def calculate(
        self,
        ragas_result: Dict[str, Any],
        judge_result: Dict[str, Any],
        hallucination_result: Dict[str, Any],
    ) -> float:
        """
        Returns a confidence score in the range [0, 100].
        """
        try:
            # ----------------------------------------------------------
            # Faithfulness component (weight 0.30)
            # ----------------------------------------------------------
            faithfulness_raw = ragas_result.get("faithfulness")
            faithfulness_val = float(faithfulness_raw) if faithfulness_raw is not None else 0.5
            faithfulness_score = faithfulness_val * 0.30

            # ----------------------------------------------------------
            # Hallucination component (weight 0.25)
            # ----------------------------------------------------------
            hall_rate = hallucination_result.get("hallucination_rate", 0.0)
            try:
                hall_rate = float(hall_rate)
            except (TypeError, ValueError):
                hall_rate = 0.0
            hallucination_factor = (1.0 - hall_rate / 100.0) * 0.25

            # ----------------------------------------------------------
            # Retriever component (weight 0.15)
            # ----------------------------------------------------------
            cp_raw = ragas_result.get("context_precision")
            cr_raw = ragas_result.get("context_recall")

            if cp_raw is not None and cr_raw is not None:
                try:
                    retriever_score = (float(cp_raw) + float(cr_raw)) / 2.0
                except (TypeError, ValueError):
                    retriever_score = 0.5
            else:
                retriever_score = 0.5

            retriever_component = retriever_score * 0.15

            # ----------------------------------------------------------
            # LLM Judge component (weight 0.20)
            # Scores are 1.0-10.0; normalise to 0-1 by dividing by 10
            # ----------------------------------------------------------
            def _safe_judge_score(key: str, default: float = 5.0) -> float:
                try:
                    return float(judge_result.get(key, default))
                except (TypeError, ValueError):
                    return default

            accuracy = _safe_judge_score("accuracy_score")
            completeness = _safe_judge_score("completeness_score")
            clarity = _safe_judge_score("clarity_score")
            citation = _safe_judge_score("citation_quality_score")

            judge_avg = (accuracy + completeness + clarity + citation) / 4.0
            judge_normalised = judge_avg / 10.0
            judge_component = judge_normalised * 0.20

            # ----------------------------------------------------------
            # Answer relevancy component (weight 0.10)
            # ----------------------------------------------------------
            relevancy_raw = ragas_result.get("answer_relevancy")
            relevancy_val = float(relevancy_raw) if relevancy_raw is not None else 0.5
            relevancy_component = relevancy_val * 0.10

            # ----------------------------------------------------------
            # Final score: sum of components × 100, clamped to [0, 100]
            # ----------------------------------------------------------
            raw_confidence = (
                faithfulness_score
                + hallucination_factor
                + retriever_component
                + judge_component
                + relevancy_component
            ) * 100.0

            confidence = max(0.0, min(100.0, raw_confidence))

            logger.info(
                "confidence_scorer.calculated",
                confidence=confidence,
                faithfulness_score=faithfulness_score,
                hallucination_factor=hallucination_factor,
                retriever_component=retriever_component,
                judge_component=judge_component,
                relevancy_component=relevancy_component,
            )

            return round(confidence, 4)

        except Exception as exc:
            logger.error("confidence_scorer.error", error=str(exc))
            return 0.0


# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------

def get_confidence_scorer() -> ConfidenceScorer:
    global _confidence_scorer_instance
    if _confidence_scorer_instance is None:
        _confidence_scorer_instance = ConfidenceScorer()
    return _confidence_scorer_instance
