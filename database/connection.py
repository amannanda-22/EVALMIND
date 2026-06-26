from dotenv import load_dotenv
load_dotenv(override=True)

import logging
from typing import Generator
from pathlib import Path
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from config.settings import get_settings
from database.models import Base

logger = logging.getLogger(__name__)

_engine = None
_SessionLocal = None


def _resolve_sqlite_path(url: str) -> str:
    """Convert a relative SQLite URL to an absolute path rooted at BASE_DIR."""
    if not url.startswith("sqlite:///"):
        return url
    path_part = url[len("sqlite:///"):]
    if path_part.startswith(":memory:"):
        return url
    p = Path(path_part)
    if not p.is_absolute():
        from config.settings import BASE_DIR
        clean = path_part.lstrip("./\\")
        p = BASE_DIR / clean
    return f"sqlite:///{p}"


def _build_engine():
    settings = get_settings()
    db_url = settings.DATABASE_URL

    if db_url.startswith("sqlite"):
        db_url = _resolve_sqlite_path(db_url)
        engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            echo=settings.DEBUG,
        )

        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_conn, connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    else:
        engine = create_engine(
            db_url,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
            echo=settings.DEBUG,
        )

    return engine


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        try:
            _engine = _build_engine()
            db_display = (
                settings.DATABASE_URL.split("@")[-1]
                if "@" in settings.DATABASE_URL
                else settings.DATABASE_URL
            )
            logger.info("Database engine created: %s", db_display)
        except Exception as exc:
            logger.warning("Primary DB unavailable (%s), falling back to SQLite", exc)
            from config.settings import BASE_DIR
            fallback_url = f"sqlite:///{BASE_DIR / 'evalMind_fallback.db'}"
            _engine = create_engine(
                fallback_url,
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
    return _engine


def get_session_local():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=get_engine(),
        )
    return _SessionLocal


def _migrate_sqlite_columns(eng) -> None:
    """
    Add any missing columns to existing SQLite tables without dropping data.

    Each column is added in its own BEGIN/COMMIT transaction so that a failure
    on one column never blocks the others. Uses only %-style stdlib logging to
    avoid TypeError from keyword-argument logging (a previous bug).
    """
    from sqlalchemy import inspect, text as sa_text

    inspector = inspect(eng)
    table_names = inspector.get_table_names()

    # ── documents table ────────────────────────────────────────────────────────
    if "documents" in table_names:
        existing_cols = {c["name"] for c in inspector.get_columns("documents")}
        doc_new_cols = [
            ("file_path",   "VARCHAR(512)"),
            ("raw_text",    "TEXT"),
            ("chunk_count", "INTEGER DEFAULT 0"),
        ]
        for col_name, col_def in doc_new_cols:
            if col_name not in existing_cols:
                try:
                    with eng.begin() as conn:
                        conn.execute(sa_text(
                            "ALTER TABLE documents ADD COLUMN %s %s" % (col_name, col_def)
                        ))
                    logger.info("sqlite_migrate: added column '%s' to 'documents'", col_name)
                except Exception as exc:
                    # Column may have been added by a concurrent process or the
                    # table was just created with the column already present.
                    logger.warning(
                        "sqlite_migrate: skipped column '%s' on 'documents': %s",
                        col_name, exc,
                    )

    # Future table migrations go here following the same pattern.


def init_db() -> None:
    eng = get_engine()
    # Create tables that don't exist yet (no-op for existing tables)
    Base.metadata.create_all(bind=eng)
    # For SQLite: add any columns that exist in the model but not in the DB
    if str(eng.url).startswith("sqlite"):
        _migrate_sqlite_columns(eng)
    logger.info("Database tables initialised.")


def get_db() -> Generator[Session, None, None]:
    SessionFactory = get_session_local()
    db = SessionFactory()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_db_health() -> bool:
    try:
        eng = get_engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.error("DB health check failed: %s", exc)
        return False


def reset_engine() -> None:
    """Drop cached engine — used in tests only."""
    global _engine, _SessionLocal
    _engine = None
    _SessionLocal = None
