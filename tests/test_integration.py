"""
Integration tests covering:
- Full evaluation pipeline (mocked Gemini/RAGAS calls)
- Database CRUD operations for evaluations
- Alert creation when confidence is below threshold
- Cost tracking record creation
- Token counting estimates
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
os.environ["CONFIDENCE_THRESHOLD"] = "60.0"
os.environ["FAITHFULNESS_THRESHOLD"] = "0.7"

import json
import pytest
from datetime import date, datetime
from unittest.mock import AsyncMock, MagicMock, patch


# ─── Database integration ──────────────────────────────────────────────────────

class TestDatabaseOperations:
    """Test basic CRUD operations against the in-memory test database."""

    def _create_user(self, db, email="db_test@example.com", username="dbtestuser"):
        from database.models import User
        user = User(
            email=email,
            username=username,
            hashed_password="$2b$12$fakehash",
            role="user",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    def _create_evaluation(self, db, user_id, **kwargs):
        from database.models import Evaluation
        defaults = dict(
            user_id=user_id,
            question="Test question?",
            answer="Test answer.",
            context_chunks='["Test context"]',
            model_used="gemini-2.5-flash",
            faithfulness=0.9,
            answer_relevancy=0.85,
            context_precision=0.88,
            context_recall=0.82,
            accuracy_score=8.5,
            completeness_score=8.0,
            clarity_score=8.5,
            citation_quality_score=8.0,
            judge_explanation="Good answer.",
            hallucination_rate=0.0,
            confidence_score=85.0,
            input_tokens=100,
            output_tokens=40,
            cost_usd=0.000019,
        )
        defaults.update(kwargs)
        evaluation = Evaluation(**defaults)
        db.add(evaluation)
        db.commit()
        db.refresh(evaluation)
        return evaluation

    def test_create_user(self, db_session):
        user = self._create_user(db_session)
        assert user.id is not None
        assert user.email == "db_test@example.com"
        assert user.role == "user"

    def test_read_user_by_email(self, db_session):
        from database.models import User
        self._create_user(db_session, email="read@example.com", username="readuser")
        found = db_session.query(User).filter(User.email == "read@example.com").first()
        assert found is not None
        assert found.username == "readuser"

    def test_create_evaluation(self, db_session):
        user = self._create_user(db_session, email="eval@example.com", username="evaluser")
        evaluation = self._create_evaluation(db_session, user.id)
        assert evaluation.id is not None
        assert evaluation.user_id == user.id
        assert evaluation.faithfulness == 0.9
        assert evaluation.confidence_score == 85.0

    def test_read_evaluations_by_user(self, db_session):
        from database.models import Evaluation
        user = self._create_user(db_session, email="multieval@example.com", username="multievaluser")
        self._create_evaluation(db_session, user.id, question="Q1?")
        self._create_evaluation(db_session, user.id, question="Q2?")

        evals = db_session.query(Evaluation).filter(Evaluation.user_id == user.id).all()
        assert len(evals) == 2

    def test_evaluation_context_chunks_json(self, db_session):
        from database.models import Evaluation
        user = self._create_user(db_session, email="json@example.com", username="jsonuser")
        chunks = ["Chunk 1 about topic A.", "Chunk 2 about topic B."]
        evaluation = self._create_evaluation(
            db_session,
            user.id,
            context_chunks=json.dumps(chunks),
        )

        fetched = db_session.query(Evaluation).filter(Evaluation.id == evaluation.id).first()
        parsed = json.loads(fetched.context_chunks)
        assert parsed == chunks

    def test_evaluation_nullable_fields(self, db_session):
        from database.models import Evaluation
        user = self._create_user(db_session, email="null@example.com", username="nulluser")
        evaluation = Evaluation(
            user_id=user.id,
            question="Minimal evaluation?",
            answer="Minimal answer.",
            context_chunks='["minimal context"]',
            model_used="gemini-2.5-flash",
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.0,
        )
        db_session.add(evaluation)
        db_session.commit()
        db_session.refresh(evaluation)

        assert evaluation.id is not None
        assert evaluation.faithfulness is None
        assert evaluation.confidence_score is None

    def test_update_evaluation(self, db_session):
        from database.models import Evaluation
        user = self._create_user(db_session, email="update@example.com", username="updateuser")
        evaluation = self._create_evaluation(db_session, user.id, confidence_score=50.0)

        evaluation.confidence_score = 75.0
        db_session.commit()
        db_session.refresh(evaluation)

        assert evaluation.confidence_score == 75.0

    def test_delete_evaluation(self, db_session):
        from database.models import Evaluation
        user = self._create_user(db_session, email="del@example.com", username="deluser")
        evaluation = self._create_evaluation(db_session, user.id)
        eval_id = evaluation.id

        db_session.delete(evaluation)
        db_session.commit()

        found = db_session.query(Evaluation).filter(Evaluation.id == eval_id).first()
        assert found is None


# ─── Alert creation ────────────────────────────────────────────────────────────

class TestAlertCreation:
    """Test that alerts are generated when thresholds are breached."""

    def _create_user(self, db, suffix="alert"):
        from database.models import User
        user = User(
            email=f"{suffix}@example.com",
            username=f"{suffix}user",
            hashed_password="hashed",
            role="user",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    def _create_evaluation(self, db, user_id, **kwargs):
        from database.models import Evaluation
        defaults = dict(
            user_id=user_id,
            question="Alert test?",
            answer="Alert answer.",
            context_chunks='["context"]',
            model_used="gemini-2.5-flash",
            input_tokens=50,
            output_tokens=20,
            cost_usd=0.0,
        )
        defaults.update(kwargs)
        e = Evaluation(**defaults)
        db.add(e)
        db.commit()
        db.refresh(e)
        return e

    def test_low_faithfulness_creates_alert(self, db_session):
        from database.models import Alert
        from api.routes.evaluate import _check_and_create_alerts

        user = self._create_user(db_session, "lowfaith")
        evaluation = self._create_evaluation(
            db_session,
            user.id,
            faithfulness=0.3,  # below 0.7 threshold
            confidence_score=80.0,
        )

        _check_and_create_alerts(db_session, evaluation, user.id)

        alerts = db_session.query(Alert).filter(
            Alert.evaluation_id == evaluation.id,
            Alert.alert_type == "low_faithfulness",
        ).all()
        assert len(alerts) >= 1
        assert alerts[0].severity == "warning"

    def test_low_confidence_creates_warning_alert(self, db_session):
        from database.models import Alert
        from api.routes.evaluate import _check_and_create_alerts

        user = self._create_user(db_session, "lowconf")
        evaluation = self._create_evaluation(
            db_session,
            user.id,
            faithfulness=0.9,
            confidence_score=50.0,  # below 60.0 threshold, above critical threshold
        )

        _check_and_create_alerts(db_session, evaluation, user.id)

        alerts = db_session.query(Alert).filter(
            Alert.evaluation_id == evaluation.id,
            Alert.alert_type == "low_confidence",
        ).all()
        assert len(alerts) >= 1

    def test_critically_low_confidence_creates_critical_alert(self, db_session):
        from database.models import Alert
        from api.routes.evaluate import _check_and_create_alerts

        user = self._create_user(db_session, "critconf")
        evaluation = self._create_evaluation(
            db_session,
            user.id,
            faithfulness=0.9,
            confidence_score=20.0,  # below 60 * 0.7 = 42 = critical threshold
        )

        _check_and_create_alerts(db_session, evaluation, user.id)

        alerts = db_session.query(Alert).filter(
            Alert.evaluation_id == evaluation.id,
            Alert.alert_type == "low_confidence",
            Alert.severity == "critical",
        ).all()
        assert len(alerts) >= 1

    def test_high_hallucination_creates_critical_alert(self, db_session):
        from database.models import Alert
        from api.routes.evaluate import _check_and_create_alerts

        user = self._create_user(db_session, "highhall")
        evaluation = self._create_evaluation(
            db_session,
            user.id,
            faithfulness=0.9,
            confidence_score=80.0,
            hallucination_rate=50.0,  # above 30% threshold
        )

        _check_and_create_alerts(db_session, evaluation, user.id)

        alerts = db_session.query(Alert).filter(
            Alert.evaluation_id == evaluation.id,
            Alert.alert_type == "high_hallucination",
        ).all()
        assert len(alerts) >= 1
        assert alerts[0].severity == "critical"

    def test_good_scores_create_no_alerts(self, db_session):
        from database.models import Alert
        from api.routes.evaluate import _check_and_create_alerts

        user = self._create_user(db_session, "goodscores")
        evaluation = self._create_evaluation(
            db_session,
            user.id,
            faithfulness=0.95,
            answer_relevancy=0.90,
            confidence_score=88.0,
            hallucination_rate=2.0,
        )

        _check_and_create_alerts(db_session, evaluation, user.id)

        alerts = db_session.query(Alert).filter(
            Alert.evaluation_id == evaluation.id,
        ).all()
        assert len(alerts) == 0


# ─── Cost tracking ─────────────────────────────────────────────────────────────

class TestCostTrackingIntegration:
    """Test cost tracking record creation and aggregation."""

    def _create_user(self, db, suffix="cost"):
        from database.models import User
        user = User(
            email=f"{suffix}@example.com",
            username=f"{suffix}user",
            hashed_password="hashed",
            role="user",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    @pytest.mark.asyncio
    async def test_cost_record_persisted(self, db_session):
        from tracker.cost_tracker import CostTracker
        from database.models import CostTracking

        tracker = CostTracker()
        user = self._create_user(db_session, "costpersist")

        await tracker.record_cost(
            db=db_session,
            input_tokens=1000,
            output_tokens=500,
            model="gemini-2.5-flash",
            user_id=user.id,
        )

        records = db_session.query(CostTracking).filter(
            CostTracking.user_id == user.id
        ).all()
        assert len(records) == 1
        assert records[0].input_tokens == 1000
        assert records[0].output_tokens == 500
        assert records[0].model == "gemini-2.5-flash"
        assert records[0].date == date.today()

    @pytest.mark.asyncio
    async def test_cost_usd_calculated_correctly(self, db_session):
        from tracker.cost_tracker import CostTracker
        from database.models import CostTracking

        tracker = CostTracker()
        user = self._create_user(db_session, "costusd")

        await tracker.record_cost(
            db=db_session,
            input_tokens=1_000_000,
            output_tokens=1_000_000,
            model="gemini-2.5-flash",
            user_id=user.id,
        )

        record = db_session.query(CostTracking).filter(
            CostTracking.user_id == user.id
        ).first()
        # 1M input @ $0.075 + 1M output @ $0.30 = $0.375
        assert abs(record.cost_usd - 0.375) < 1e-4

    @pytest.mark.asyncio
    async def test_multiple_cost_records(self, db_session):
        from tracker.cost_tracker import CostTracker
        from database.models import CostTracking

        tracker = CostTracker()
        user = self._create_user(db_session, "multicost")

        for _ in range(3):
            await tracker.record_cost(
                db=db_session,
                input_tokens=100,
                output_tokens=50,
                model="gemini-2.5-flash",
                user_id=user.id,
            )

        records = db_session.query(CostTracking).filter(
            CostTracking.user_id == user.id
        ).all()
        assert len(records) == 3

    @pytest.mark.asyncio
    async def test_daily_summary_aggregation(self, db_session):
        from tracker.cost_tracker import CostTracker
        from database.models import CostTracking

        tracker = CostTracker()
        user = self._create_user(db_session, "dailysummary")

        # Create 2 records for today
        await tracker.record_cost(
            db=db_session,
            input_tokens=500,
            output_tokens=200,
            model="gemini-2.5-flash",
            user_id=user.id,
        )
        await tracker.record_cost(
            db=db_session,
            input_tokens=500,
            output_tokens=200,
            model="gemini-2.5-flash",
            user_id=user.id,
        )

        summary = await tracker.get_daily_summary(db=db_session, days=1)
        assert isinstance(summary, list)

    @pytest.mark.asyncio
    async def test_monthly_total(self, db_session):
        from tracker.cost_tracker import CostTracker

        tracker = CostTracker()
        user = self._create_user(db_session, "monthly")

        await tracker.record_cost(
            db=db_session,
            input_tokens=1000,
            output_tokens=500,
            model="gemini-2.5-flash",
            user_id=user.id,
        )

        total = await tracker.get_monthly_total(db=db_session)
        assert isinstance(total, float)
        assert total >= 0.0


# ─── Token counting ────────────────────────────────────────────────────────────

class TestTokenCounting:
    """Test the token estimation logic in CoreEvaluator."""

    def setup_method(self):
        from evaluator.core_evaluator import CoreEvaluator
        self.evaluator = CoreEvaluator()

    def test_empty_string_is_zero(self):
        assert self.evaluator._estimate_tokens("") == 0

    def test_single_word(self):
        # "hello" = 1 word * 1.3 = 1
        assert self.evaluator._estimate_tokens("hello") == 1

    def test_ten_words(self):
        text = " ".join(["word"] * 10)
        count = self.evaluator._estimate_tokens(text)
        assert count == int(10 * 1.3)

    def test_scales_with_length(self):
        short = self.evaluator._estimate_tokens("short text")
        medium = self.evaluator._estimate_tokens(" ".join(["word"] * 100))
        long_ = self.evaluator._estimate_tokens(" ".join(["word"] * 1000))
        assert short < medium < long_

    @pytest.mark.asyncio
    async def test_evaluate_token_sum_in_result(self):
        """Token counts in evaluate() result should be positive integers."""
        result = await self.evaluator.evaluate(
            question="What is machine learning?",
            answer="Machine learning is a subset of AI that enables computers to learn from data.",
            context_chunks=[
                "Machine learning uses statistical techniques to give computers the ability to learn.",
                "It is a type of artificial intelligence.",
            ],
        )
        assert isinstance(result["input_tokens"], int)
        assert isinstance(result["output_tokens"], int)
        assert result["input_tokens"] > 0
        assert result["output_tokens"] > 0
