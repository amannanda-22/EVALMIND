"""
Full API integration tests covering:
- Auth endpoints (register, login, refresh, me)
- Health/liveness/readiness probes
- Evaluation endpoint (mocked pipeline)
- Metrics, alerts, history, documents endpoints
- Authorization (403 for non-admin, 401 for unauthenticated)
- Pagination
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

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ─── Auth: Register ────────────────────────────────────────────────────────────

class TestAuthRegister:
    def test_register_success(self, client):
        resp = client.post(
            "/api/v1/auth/register",
            json={
                "email": "newuser@example.com",
                "username": "newuser",
                "password": "securepass123",
                "role": "user",
            },
        )
        assert resp.status_code in (200, 201), resp.text
        data = resp.json()
        assert "email" in data or "id" in data

    def test_register_duplicate_email(self, client):
        payload = {
            "email": "dup@example.com",
            "username": "dupuser",
            "password": "securepass123",
            "role": "user",
        }
        client.post("/api/v1/auth/register", json=payload)
        resp = client.post(
            "/api/v1/auth/register",
            json={**payload, "username": "dupuser2"},
        )
        assert resp.status_code in (400, 409, 422), resp.text

    def test_register_duplicate_username(self, client):
        client.post(
            "/api/v1/auth/register",
            json={
                "email": "user1dup@example.com",
                "username": "sameusername",
                "password": "pass12345",
                "role": "user",
            },
        )
        resp = client.post(
            "/api/v1/auth/register",
            json={
                "email": "user2dup@example.com",
                "username": "sameusername",
                "password": "pass12345",
                "role": "user",
            },
        )
        assert resp.status_code in (400, 409, 422), resp.text

    def test_register_missing_email(self, client):
        resp = client.post(
            "/api/v1/auth/register",
            json={"username": "noemail", "password": "pass12345"},
        )
        assert resp.status_code == 422

    def test_register_missing_password(self, client):
        resp = client.post(
            "/api/v1/auth/register",
            json={"email": "nop@example.com", "username": "nopuser"},
        )
        assert resp.status_code == 422


# ─── Auth: Login ──────────────────────────────────────────────────────────────

class TestAuthLogin:
    def test_login_success(self, client):
        client.post(
            "/api/v1/auth/register",
            json={
                "email": "login@example.com",
                "username": "loginuser",
                "password": "loginpass123",
                "role": "user",
            },
        )
        resp = client.post(
            "/api/v1/auth/login",
            json={"email": "login@example.com", "password": "loginpass123"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert "access_token" in data
        assert "token_type" in data

    def test_login_wrong_password(self, client):
        client.post(
            "/api/v1/auth/register",
            json={
                "email": "wp@example.com",
                "username": "wpuser",
                "password": "correctpass123",
                "role": "user",
            },
        )
        resp = client.post(
            "/api/v1/auth/login",
            json={"email": "wp@example.com", "password": "wrongpass123"},
        )
        assert resp.status_code in (400, 401, 403), resp.text

    def test_login_nonexistent_user(self, client):
        resp = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "pass12345"},
        )
        assert resp.status_code in (400, 401, 403, 404), resp.text


# ─── Auth: Token Refresh & Me ─────────────────────────────────────────────────

class TestAuthTokenAndMe:
    def test_get_me_with_valid_token(self, client, auth_headers):
        resp = client.get("/api/v1/auth/me", headers=auth_headers)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert "email" in data or "username" in data

    def test_get_me_without_token(self, client):
        resp = client.get("/api/v1/auth/me")
        assert resp.status_code == 401, resp.text

    def test_get_me_invalid_token(self, client):
        resp = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer invalidtoken.invalid.invalid"},
        )
        assert resp.status_code == 401, resp.text

    def test_refresh_token(self, client):
        client.post(
            "/api/v1/auth/register",
            json={
                "email": "refresh@example.com",
                "username": "refreshuser",
                "password": "refreshpass123",
                "role": "user",
            },
        )
        login_resp = client.post(
            "/api/v1/auth/login",
            json={"email": "refresh@example.com", "password": "refreshpass123"},
        )
        refresh_token = login_resp.json().get("refresh_token")
        if refresh_token:
            resp = client.post(
                "/api/v1/auth/refresh",
                json={"refresh_token": refresh_token},
            )
            assert resp.status_code in (200, 201), resp.text
            assert "access_token" in resp.json()


# ─── Health endpoints ──────────────────────────────────────────────────────────

class TestHealthEndpoints:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"

    def test_live(self, client):
        resp = client.get("/live")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "alive"

    def test_ready(self, client):
        resp = client.get("/ready")
        assert resp.status_code in (200, 503)
        data = resp.json()
        assert "database" in data or "status" in data


# ─── Evaluate endpoint ────────────────────────────────────────────────────────

class TestEvaluateEndpoint:
    def _mock_pipeline(self):
        from database.models import Evaluation
        from datetime import datetime

        mock_eval = Evaluation(
            id=1,
            user_id=1,
            question="What is the capital of France?",
            answer="The capital of France is Paris.",
            context_chunks='["France capital is Paris."]',
            model_used="gemini-2.5-flash",
            faithfulness=0.95,
            answer_relevancy=0.88,
            context_precision=0.90,
            context_recall=0.85,
            accuracy_score=9.0,
            completeness_score=8.5,
            clarity_score=9.0,
            citation_quality_score=8.0,
            judge_explanation="Accurate answer.",
            hallucination_rate=0.0,
            hallucination_details=None,
            confidence_score=88.5,
            input_tokens=150,
            output_tokens=50,
            cost_usd=0.000026,
            created_at=datetime.utcnow(),
        )
        return mock_eval

    def test_evaluate_unauthorized(self, client, sample_evaluation_request):
        resp = client.post("/api/v1/evaluate/", json=sample_evaluation_request)
        assert resp.status_code == 401, resp.text

    def test_evaluate_with_auth_mocked(self, client, auth_headers, sample_evaluation_request):
        mock_eval = self._mock_pipeline()

        with patch(
            "api.routes.evaluate._run_full_evaluation",
            new_callable=AsyncMock,
            return_value=mock_eval,
        ):
            resp = client.post(
                "/api/v1/evaluate/",
                json=sample_evaluation_request,
                headers=auth_headers,
            )

        assert resp.status_code in (200, 201), resp.text
        data = resp.json()
        assert "confidence_score" in data
        assert "faithfulness" in data
        assert data["faithfulness"] == 0.95

    def test_evaluate_empty_question_rejected(self, client, auth_headers):
        resp = client.post(
            "/api/v1/evaluate/",
            json={
                "question": "",
                "answer": "Some answer",
                "context_chunks": ["Some context"],
            },
            headers=auth_headers,
        )
        assert resp.status_code == 422, resp.text

    def test_evaluate_empty_context_rejected(self, client, auth_headers):
        resp = client.post(
            "/api/v1/evaluate/",
            json={
                "question": "What is Python?",
                "answer": "A programming language",
                "context_chunks": [],
            },
            headers=auth_headers,
        )
        assert resp.status_code == 422, resp.text


# ─── Metrics endpoints ────────────────────────────────────────────────────────

class TestMetricsEndpoints:
    def test_metrics_summary_unauthorized(self, client):
        resp = client.get("/api/v1/metrics/summary")
        assert resp.status_code == 401, resp.text

    def test_metrics_summary_authorized(self, client, auth_headers):
        resp = client.get("/api/v1/metrics/summary", headers=auth_headers)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert isinstance(data, dict)

    def test_metrics_worst_unauthorized(self, client):
        resp = client.get("/api/v1/metrics/worst")
        assert resp.status_code == 401, resp.text

    def test_metrics_worst_authorized(self, client, auth_headers):
        resp = client.get("/api/v1/metrics/worst", headers=auth_headers)
        assert resp.status_code == 200, resp.text


# ─── Alerts endpoints ──────────────────────────────────────────────────────────

class TestAlertsEndpoints:
    def test_alerts_unauthorized(self, client):
        resp = client.get("/api/v1/alerts/")
        assert resp.status_code == 401, resp.text

    def test_alerts_list_authorized(self, client, auth_headers):
        resp = client.get("/api/v1/alerts/", headers=auth_headers)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert isinstance(data, (list, dict))

    def test_alerts_pagination(self, client, auth_headers):
        resp = client.get("/api/v1/alerts/?page=1&per_page=5", headers=auth_headers)
        assert resp.status_code == 200, resp.text

    def test_alerts_invalid_page(self, client, auth_headers):
        resp = client.get("/api/v1/alerts/?page=0&per_page=5", headers=auth_headers)
        assert resp.status_code in (200, 422), resp.text


# ─── History endpoint ──────────────────────────────────────────────────────────

class TestHistoryEndpoint:
    def test_history_unauthorized(self, client):
        resp = client.get("/api/v1/history/")
        assert resp.status_code == 401, resp.text

    def test_history_authorized(self, client, auth_headers):
        resp = client.get("/api/v1/history/", headers=auth_headers)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert isinstance(data, (list, dict))

    def test_history_pagination(self, client, auth_headers):
        resp = client.get("/api/v1/history/?page=1&per_page=10", headers=auth_headers)
        assert resp.status_code == 200, resp.text


# ─── Documents endpoint ────────────────────────────────────────────────────────

class TestDocumentsEndpoint:
    def test_documents_stats_unauthorized(self, client):
        resp = client.get("/api/v1/metrics/documents")
        assert resp.status_code == 401, resp.text

    def test_documents_stats_authorized(self, client, auth_headers):
        resp = client.get("/api/v1/metrics/documents", headers=auth_headers)
        assert resp.status_code in (200, 404), resp.text


# ─── Admin endpoints ───────────────────────────────────────────────────────────

class TestAdminEndpoints:
    def test_admin_users_unauthorized(self, client):
        resp = client.get("/api/v1/admin/users")
        assert resp.status_code == 401, resp.text

    def test_admin_users_regular_user_forbidden(self, client, auth_headers):
        resp = client.get("/api/v1/admin/users", headers=auth_headers)
        assert resp.status_code == 403, resp.text

    def test_admin_users_admin_authorized(self, client, admin_headers):
        resp = client.get("/api/v1/admin/users", headers=admin_headers)
        assert resp.status_code == 200, resp.text

    def test_admin_stats_regular_user_forbidden(self, client, auth_headers):
        resp = client.get("/api/v1/admin/stats", headers=auth_headers)
        assert resp.status_code == 403, resp.text

    def test_admin_stats_admin_authorized(self, client, admin_headers):
        resp = client.get("/api/v1/admin/stats", headers=admin_headers)
        assert resp.status_code == 200, resp.text
