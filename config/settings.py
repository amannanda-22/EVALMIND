"""
Settings module — MUST be the first thing loaded.
Loads .env.{ENVIRONMENT} automatically so local dev never needs manual file copies.
"""
import os
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent

# ── Bootstrap env-file loading ────────────────────────────────────────────────
# Load order (later overrides earlier):
#   1. .env            (shared defaults, optional)
#   2. .env.{ENVIRONMENT}  (environment-specific, e.g. .env.development)
# ENVIRONMENT itself can be pre-set in the shell or CI; defaults to "development".
def _bootstrap_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        _env = os.environ.get("ENVIRONMENT", "development")
        for candidate in [BASE_DIR / ".env", BASE_DIR / f".env.{_env}"]:
            if candidate.exists():
                load_dotenv(candidate, override=True)
    except ImportError:
        pass  # python-dotenv not yet installed (e.g. bare pip install step)

_bootstrap_dotenv()

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Application ──────────────────────────────────────────
    APP_NAME: str = "EvalMind"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = Field(default="development")
    DEBUG: bool = Field(default=False)
    SECRET_KEY: str = Field(default="dev-secret-key-change-in-production")

    # ── Database ─────────────────────────────────────────────
    # Default to SQLite so the app works immediately after cloning.
    DATABASE_URL: str = Field(default=f"sqlite:///{BASE_DIR / 'evalMind_dev.db'}")

    # ── Redis ────────────────────────────────────────────────
    REDIS_URL: str = Field(default="redis://localhost:6379/0")
    REDIS_ENABLED: bool = Field(default=False)   # Off by default; Docker sets True

    # ── Google AI ────────────────────────────────────────────
    GOOGLE_API_KEY: str = Field(default="")
    GEMINI_MODEL: str = Field(default="gemini-2.5-flash")
    GEMINI_JUDGE_MODEL: str = Field(default="gemini-2.5-flash")

    # ── JWT ──────────────────────────────────────────────────
    JWT_SECRET_KEY: str = Field(default="dev-jwt-secret-change-in-production")
    JWT_ALGORITHM: str = Field(default="HS256")
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=30)
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = Field(default=7)

    # ── Rate Limiting ────────────────────────────────────────
    RATE_LIMIT_PER_MINUTE: int = Field(default=60)

    # ── Gmail ────────────────────────────────────────────────
    GMAIL_USER: str = Field(default="")
    GMAIL_APP_PASSWORD: str = Field(default="")
    ALERT_EMAIL_RECIPIENT: str = Field(default="")

    # ── Quality Thresholds ───────────────────────────────────
    FAITHFULNESS_THRESHOLD: float = Field(default=0.7)
    RELEVANCY_THRESHOLD: float = Field(default=0.7)
    CONFIDENCE_THRESHOLD: float = Field(default=60.0)

    # ── Cost Tracking ────────────────────────────────────────
    GEMINI_INPUT_COST_PER_1M: float = Field(default=0.075)
    GEMINI_OUTPUT_COST_PER_1M: float = Field(default=0.30)

    # ── Monitoring ───────────────────────────────────────────
    PROMETHEUS_ENABLED: bool = Field(default=True)

    # ── Cache ────────────────────────────────────────────────
    CACHE_TTL_SECONDS: int = Field(default=3600)

    # ── Paths ────────────────────────────────────────────────
    DATA_DIR: Path = Field(default=BASE_DIR / "data")
    LOGS_DIR: Path = Field(default=BASE_DIR / "logs")

    # ── Frontend ─────────────────────────────────────────────
    API_BASE_URL: str = Field(default="http://localhost:8000/api/v1")

    model_config = {
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    def is_development(self) -> bool:
        return self.ENVIRONMENT == "development"

    def is_testing(self) -> bool:
        return self.ENVIRONMENT == "testing"

    def ensure_dirs(self) -> None:
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.LOGS_DIR.mkdir(parents=True, exist_ok=True)


_settings_instance: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
        _settings_instance.ensure_dirs()
    return _settings_instance


def reset_settings() -> None:
    """Force re-read of settings (used in tests only)."""
    global _settings_instance
    _settings_instance = None
