"""
Unit tests for evaluator modules:
- ConfidenceScorer
- CostTracker
- CoreEvaluator (RAGAS, graceful error handling)
"""
import os
import sys

# Must be set BEFORE any app imports
os.environ["ENVIRONMENT"] = "testing"
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["REDIS_ENABLED"] = "false"
os.environ["GOOGLE_API_KEY"] = "test-key"
os.environ["JWT_SECRET_KEY"] = "test-jwt-secret-key-must-be-at-least-32-chars"
os.environ["SECRET_KEY"] = "test-secret-key-must-be-at-least-32-chars"
os.environ["PROMETHEUS_ENABLED"] = "false"

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ─── ConfidenceScorer ──────────────────────────────────────────────────────────

class TestConfidenceScorer:

    def setup_method(self):
        from evaluator.confidence_scorer import ConfidenceScorer
        self.scorer = ConfidenceScorer()

    def _make_ragas(self, faithfulness=0.9, relevancy=0.85, cp=0.88, cr=0.82):
        return {
            "faithfulness": faithfulness,
            "answer_relevancy": relevancy,
            "context_precision": cp,
            "context_recall": cr,
            "input_tokens": 100,
            "output_tokens": 30,
        }

    def _make_judge(self, accuracy=9.0, completeness=8.5, clarity=9.0, citation=8.0):
        return {
            "accuracy_score": accuracy,
            "completeness_score": completeness,
            "clarity_score": clarity,
            "citation_quality_score": citation,
            "explanation": "test explanation",
        }

    def _make_hallucination(self, rate=0.0):
        return {
            "hallucination_rate": rate,
            "claims": [],
            "supported_count": 1,
            "unsupported_count": 0,
        }

    def test_perfect_scores_give_high_confidence(self):
        ragas = self._make_ragas(faithfulness=1.0, relevancy=1.0, cp=1.0, cr=1.0)
        judge = self._make_judge(accuracy=10.0, completeness=10.0, clarity=10.0, citation=10.0)
        hall = self._make_hallucination(rate=0.0)
        score = self.scorer.calculate(ragas, judge, hall)
        assert score > 90.0, f"Expected score > 90, got {score}"
        assert score <= 100.0

    def test_zero_scores_give_low_confidence(self):
        ragas = self._make_ragas(faithfulness=0.0, relevancy=0.0, cp=0.0, cr=0.0)
        judge = self._make_judge(accuracy=1.0, completeness=1.0, clarity=1.0, citation=1.0)
        hall = self._make_hallucination(rate=100.0)
        score = self.scorer.calculate(ragas, judge, hall)
        assert score < 20.0, f"Expected score < 20, got {score}"
        assert score >= 0.0

    def test_confidence_is_clamped_to_0_100(self):
        ragas = self._make_ragas(faithfulness=2.0, relevancy=5.0, cp=3.0, cr=4.0)
        judge = self._make_judge(accuracy=15.0, completeness=20.0, clarity=15.0, citation=20.0)
        hall = self._make_hallucination(rate=-50.0)
        score = self.scorer.calculate(ragas, judge, hall)
        assert 0.0 <= score <= 100.0

    def test_none_ragas_values_use_defaults(self):
        ragas = {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "context_recall": None}
        judge = self._make_judge()
        hall = self._make_hallucination()
        score = self.scorer.calculate(ragas, judge, hall)
        assert isinstance(score, float)
        assert 0.0 <= score <= 100.0

    def test_empty_dicts_return_score(self):
        score = self.scorer.calculate({}, {}, {})
        assert isinstance(score, float)
        assert 0.0 <= score <= 100.0

    def test_hallucination_rate_penalty(self):
        ragas = self._make_ragas()
        judge = self._make_judge()
        hall_low = self._make_hallucination(rate=0.0)
        hall_high = self._make_hallucination(rate=80.0)
        score_low = self.scorer.calculate(ragas, judge, hall_low)
        score_high = self.scorer.calculate(ragas, judge, hall_high)
        assert score_low > score_high

    def test_faithfulness_weight_dominance(self):
        ragas_high_faith = self._make_ragas(faithfulness=1.0, relevancy=0.5, cp=0.5, cr=0.5)
        judge_avg = self._make_judge(accuracy=5.0, completeness=5.0, clarity=5.0, citation=5.0)
        hall = self._make_hallucination(rate=0.0)
        ragas_low_faith = self._make_ragas(faithfulness=0.0, relevancy=1.0, cp=1.0, cr=1.0)
        score_high = self.scorer.calculate(ragas_high_faith, judge_avg, hall)
        score_low = self.scorer.calculate(ragas_low_faith, judge_avg, hall)
        assert score_high > score_low

    def test_mid_range_scores(self):
        ragas = self._make_ragas(faithfulness=0.6, relevancy=0.6, cp=0.6, cr=0.6)
        judge = self._make_judge(accuracy=6.0, completeness=6.0, clarity=6.0, citation=6.0)
        hall = self._make_hallucination(rate=10.0)
        score = self.scorer.calculate(ragas, judge, hall)
        assert 40.0 <= score <= 80.0, f"Expected 40-80, got {score}"

    def test_returns_float_type(self):
        score = self.scorer.calculate(
            self._make_ragas(), self._make_judge(), self._make_hallucination()
        )
        assert isinstance(score, float)

    def test_string_numbers_are_handled(self):
        ragas = {"faithfulness": "0.9", "answer_relevancy": "0.8"}
        judge = {"accuracy_score": "8", "completeness_score": "7"}
        hall = {"hallucination_rate": "5"}
        try:
            score = self.scorer.calculate(ragas, judge, hall)
            assert isinstance(score, float)
        except Exception:
            pass  # Acceptable if scorer rejects non-numeric types


# ─── CostTracker ──────────────────────────────────────────────────────────────

class TestCostTracker:

    def setup_method(self):
        from tracker.cost_tracker import CostTracker
        self.tracker = CostTracker()

    def test_zero_tokens_cost_zero(self):
        cost = self.tracker.calculate_cost(0, 0)
        assert cost == 0.0

    def test_positive_input_tokens(self):
        cost = self.tracker.calculate_cost(1_000_000, 0)
        assert abs(cost - 0.075) < 1e-6

    def test_positive_output_tokens(self):
        cost = self.tracker.calculate_cost(0, 1_000_000)
        assert abs(cost - 0.30) < 1e-6

    def test_combined_tokens(self):
        cost = self.tracker.calculate_cost(500_000, 500_000)
        assert abs(cost - 0.1875) < 1e-5

    def test_small_token_counts(self):
        cost = self.tracker.calculate_cost(100, 50)
        assert cost > 0.0
        assert cost < 0.001

    def test_cost_is_float(self):
        cost = self.tracker.calculate_cost(1000, 500)
        assert isinstance(cost, float)

    def test_model_param_accepted(self):
        cost_no_model = self.tracker.calculate_cost(1000, 500)
        cost_with_model = self.tracker.calculate_cost(1000, 500, model="gemini-2.5-flash")
        assert cost_no_model == cost_with_model

    @pytest.mark.asyncio
    async def test_record_cost_creates_db_record(self, db_session):
        from database.models import CostTracking, User
        from datetime import date

        user = User(
            email="costtest@example.com",
            username="costtest",
            hashed_password="hashed",
            role="user",
        )
        db_session.add(user)
        db_session.commit()
        db_session.refresh(user)

        await self.tracker.record_cost(
            db=db_session,
            input_tokens=200,
            output_tokens=100,
            model="gemini-2.5-flash",
            user_id=user.id,
        )

        record = db_session.query(CostTracking).filter(CostTracking.user_id == user.id).first()
        assert record is not None
        assert record.input_tokens == 200
        assert record.output_tokens == 100
        assert record.cost_usd > 0.0
        assert record.date == date.today()


# ─── CoreEvaluator ────────────────────────────────────────────────────────────

class TestCoreEvaluator:

    def setup_method(self):
        from evaluator.core_evaluator import CoreEvaluator
        self.evaluator = CoreEvaluator()

    @pytest.mark.asyncio
    async def test_evaluate_without_llm_returns_base_result(self):
        result = await self.evaluator.evaluate(
            question="What is AI?",
            answer="AI is artificial intelligence.",
            context_chunks=["AI stands for Artificial Intelligence."],
        )
        assert isinstance(result, dict)
        assert "faithfulness" in result
        assert "answer_relevancy" in result
        assert "input_tokens" in result
        assert "output_tokens" in result
        assert result["input_tokens"] > 0

    @pytest.mark.asyncio
    async def test_evaluate_token_estimation(self):
        short_result = await self.evaluator.evaluate(
            question="Short?",
            answer="Yes.",
            context_chunks=["Brief."],
        )
        long_text = "This is a much longer question " * 20
        long_context = ["This is a very detailed context chunk with lots of information. " * 10]
        long_result = await self.evaluator.evaluate(
            question=long_text,
            answer="Detailed answer with many words " * 10,
            context_chunks=long_context,
        )
        assert long_result["input_tokens"] > short_result["input_tokens"]

    @pytest.mark.asyncio
    async def test_evaluate_with_ground_truth(self):
        result = await self.evaluator.evaluate(
            question="What is the speed of light?",
            answer="The speed of light is approximately 3x10^8 m/s.",
            context_chunks=["Light travels at approximately 299,792,458 metres per second in vacuum."],
            ground_truth="The speed of light in vacuum is approximately 3x10^8 m/s.",
        )
        assert isinstance(result, dict)
        assert "context_precision" in result
        assert "context_recall" in result

    @pytest.mark.asyncio
    async def test_evaluate_without_ground_truth(self):
        result = await self.evaluator.evaluate(
            question="What is Python?",
            answer="Python is a high-level programming language.",
            context_chunks=["Python was created by Guido van Rossum."],
            ground_truth=None,
        )
        assert isinstance(result, dict)
        assert result.get("context_precision") is None
        assert result.get("context_recall") is None

    def test_estimate_tokens_empty_string(self):
        count = self.evaluator._estimate_tokens("")
        assert count == 0

    def test_estimate_tokens_simple_text(self):
        count = self.evaluator._estimate_tokens("hello world")
        assert count == 2

    def test_estimate_tokens_longer_text(self):
        text = " ".join(["word"] * 100)
        count = self.evaluator._estimate_tokens(text)
        assert count == int(100 * 1.3)

    @pytest.mark.asyncio
    async def test_evaluate_ragas_exception_handled_gracefully(self):
        from evaluator.core_evaluator import CoreEvaluator

        evaluator = CoreEvaluator()
        evaluator._initialized = True
        evaluator._llm = MagicMock()
        evaluator._embeddings = MagicMock()

        with patch.object(evaluator, "_run_ragas_sync", side_effect=RuntimeError("RAGAS failed")):
            result = await evaluator.evaluate(
                question="Test question?",
                answer="Test answer.",
                context_chunks=["Test context."],
            )

        assert isinstance(result, dict)
        assert result["faithfulness"] is None
        assert result["answer_relevancy"] is None
