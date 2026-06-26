"""
Test configuration — forces testing environment BEFORE any app imports,
then wires a shared in-memory SQLite engine into FastAPI's dependency injection.
"""
import os
import sys

# Set all env vars BEFORE any app module is imported
os.environ["ENVIRONMENT"] = "testing"
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["REDIS_ENABLED"] = "false"
os.environ["GOOGLE_API_KEY"] = "test-key"
os.environ["JWT_SECRET_KEY"] = "test-jwt-secret-key-must-be-at-least-32-chars"
os.environ["SECRET_KEY"] = "test-secret-key-must-be-at-least-32-chars"
os.environ["PROMETHEUS_ENABLED"] = "false"
os.environ["CONFIDENCE_THRESHOLD"] = "60.0"
os.environ["FAITHFULNESS_THRESHOLD"] = "0.7"

from dotenv import load_dotenv
load_dotenv(override=True)   # load any leftover .env (our env vars win due to override order)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base


# ─── Engine / session fixtures ─────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_engine():
    """Single in-memory SQLite engine for the whole test session."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)


@pytest.fixture(scope="function")
def db_session(test_engine):
    """Transactional DB session that rolls back after each test."""
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestSession()
    yield session
    session.rollback()
    session.close()


# ─── FastAPI test client ────────────────────────────────────────────────────────

@pytest.fixture(scope="function")
def client(db_session):
    """Override get_db with the test session and return a TestClient."""
    # Reset singleton caches so tests don't inherit stale state
    import config.settings as _cfg
    _cfg._settings_instance = None

    import database.connection as _dbconn
    _dbconn._engine = None
    _dbconn._SessionLocal = None

    from database.connection import get_db
    from api.main import create_app

    # Re-create app to pick up fresh dependency state
    app = create_app()

    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c

    app.dependency_overrides.clear()


# ─── Auth helpers ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="function")
def auth_headers(client):
    """Register a regular user and return Bearer auth headers."""
    client.post(
        "/api/v1/auth/register",
        json={
            "email": "test@example.com",
            "username": "testuser",
            "password": "testpassword123",
            "role": "user",
        },
    )
    resp = client.post(
        "/api/v1/auth/login",
        json={"email": "test@example.com", "password": "testpassword123"},
    )
    token = resp.json().get("access_token", "")
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="function")
def admin_headers(client):
    """Register an admin user and return Bearer auth headers."""
    client.post(
        "/api/v1/auth/register",
        json={
            "email": "admin@example.com",
            "username": "adminuser",
            "password": "adminpassword123",
            "role": "admin",
        },
    )
    resp = client.post(
        "/api/v1/auth/login",
        json={"email": "admin@example.com", "password": "adminpassword123"},
    )
    token = resp.json().get("access_token", "")
    return {"Authorization": f"Bearer {token}"}


# ─── Sample data fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def sample_evaluation_request():
    return {
        "question": "What is the capital of France?",
        "answer": "The capital of France is Paris.",
        "context_chunks": [
            "France is a country in Western Europe. Its capital city is Paris.",
            "Paris, located in northern France, has been the capital since the 10th century.",
        ],
        "ground_truth": "Paris is the capital of France.",
        "model_used": "gemini-2.5-flash",
    }


@pytest.fixture
def mock_ragas_result():
    return {
        "faithfulness": 0.95,
        "answer_relevancy": 0.88,
        "context_precision": 0.90,
        "context_recall": 0.85,
        "input_tokens": 150,
        "output_tokens": 50,
    }


@pytest.fixture
def mock_judge_result():
    return {
        "accuracy_score": 9.0,
        "completeness_score": 8.5,
        "clarity_score": 9.0,
        "citation_quality_score": 8.0,
        "explanation": "The answer accurately identifies Paris as the capital of France.",
        "input_tokens": 200,
        "output_tokens": 100,
    }


@pytest.fixture
def mock_hallucination_result():
    return {
        "claims": [
            {
                "claim": "France capital is Paris",
                "verdict": "SUPPORTED",
                "evidence": "Paris is the capital...",
            }
        ],
        "hallucination_rate": 0.0,
        "supported_count": 1,
        "unsupported_count": 0,
        "uncertain_count": 0,
        "total_claims": 1,
        "details_json": '[{"claim": "France capital is Paris", "verdict": "SUPPORTED", "evidence": "Paris is the capital"}]',
    }
