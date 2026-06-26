from dotenv import load_dotenv
load_dotenv(override=True)

import json
import time
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.middleware.logging import RequestLoggingMiddleware, configure_structlog
from config.settings import get_settings

# Configure structlog immediately at import time so any module-level
# structlog.get_logger() calls work before the lifespan fires.
configure_structlog()

settings = get_settings()
logger = structlog.get_logger(__name__)


# ─── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    configure_structlog()   # Re-apply in case env changed after import

    logger.info(
        "app_starting",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
    )

    try:
        from database.connection import init_db
        init_db()
        logger.info("database_initialized")
    except Exception as exc:
        logger.error("database_init_failed", error=str(exc))

    logger.info("app_started", environment=settings.ENVIRONMENT)

    yield  # app is running

    # Shutdown
    logger.info("app_stopping", app_name=settings.APP_NAME)


# ─── App factory ─────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="EvalMind",
        description="LLM Output Quality Monitor — evaluate faithfulness, relevancy, hallucination, and confidence of RAG responses.",
        version=settings.APP_VERSION,
        lifespan=lifespan,
        docs_url="/docs" if not settings.is_production() else None,
        redoc_url="/redoc" if not settings.is_production() else None,
        openapi_url="/openapi.json" if not settings.is_production() else None,
    )

    # ── CORS ──────────────────────────────────────────────────
    allow_origins = [settings.API_BASE_URL] if settings.is_production() else ["*"]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request logging middleware ────────────────────────────
    app.add_middleware(RequestLoggingMiddleware)

    # ── Rate limiting ─────────────────────────────────────────
    from api.middleware.rate_limit import setup_rate_limiting
    setup_rate_limiting(app)

    # ── Prometheus request recording middleware ────────────────
    if settings.PROMETHEUS_ENABLED:
        @app.middleware("http")
        async def prometheus_middleware(request: Request, call_next):
            start = time.perf_counter()
            response = await call_next(request)
            duration = time.perf_counter() - start
            try:
                from monitoring.prometheus import record_request
                record_request(
                    method=request.method,
                    path=request.url.path,
                    status_code=response.status_code,
                    duration=duration,
                )
            except Exception:
                pass
            return response

    # ── Exception handlers ────────────────────────────────────

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        logger.warning(
            "http_exception",
            path=request.url.path,
            status_code=exc.status_code,
            detail=exc.detail,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        logger.warning("validation_error", path=request.url.path, errors=errors)
        messages = []
        for error in errors:
            loc = " -> ".join(str(loc) for loc in error.get("loc", []))
            msg = error.get("msg", "Invalid value")
            messages.append(f"{loc}: {msg}" if loc else msg)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": messages},
        )

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc: Any) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": f"Route '{request.url.path}' not found"},
        )

    @app.exception_handler(500)
    async def internal_error_handler(request: Request, exc: Any) -> JSONResponse:
        logger.error("internal_server_error", path=request.url.path, error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    # ── Health / system endpoints (NOT under /api/v1) ────────

    @app.get("/health", tags=["System"], include_in_schema=False)
    async def health() -> dict:
        return {"status": "healthy", "version": settings.APP_VERSION}

    @app.get("/live", tags=["System"], include_in_schema=False)
    async def liveness() -> dict:
        return {"status": "alive"}

    @app.get("/ready", tags=["System"], include_in_schema=False)
    async def readiness() -> JSONResponse:
        checks: dict = {}
        all_ok = True

        try:
            from database.connection import check_db_health
            db_ok = check_db_health()
            checks["database"] = "ok" if db_ok else "error"
            if not db_ok:
                all_ok = False
        except Exception as exc:
            checks["database"] = f"error: {str(exc)}"
            all_ok = False

        # Redis is optional — in-memory fallback is acceptable
        try:
            from cache.redis_cache import get_cache_manager
            cache_mgr = get_cache_manager()
            redis_ok = cache_mgr.health_check()
            checks["redis"] = "ok" if redis_ok else "fallback_in_memory"
        except Exception as exc:
            checks["redis"] = f"unavailable: {str(exc)}"

        checks["status"] = "ready" if all_ok else "not_ready"

        return JSONResponse(
            status_code=status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
            content=checks,
        )

    @app.get("/metrics", tags=["System"], include_in_schema=False)
    async def prometheus_metrics() -> PlainTextResponse:
        if not settings.PROMETHEUS_ENABLED:
            return PlainTextResponse("Prometheus metrics disabled", status_code=200)
        try:
            from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
            return PlainTextResponse(
                content=generate_latest().decode("utf-8"),
                media_type=CONTENT_TYPE_LATEST,
            )
        except ImportError:
            return PlainTextResponse("prometheus_client not installed", status_code=200)

    # ── API v1 routers ────────────────────────────────────────
    from api.auth.router import router as auth_router
    from api.routes.admin import router as admin_router
    from api.routes.alerts import router as alerts_router
    from api.routes.analytics import router as analytics_router
    from api.routes.documents import router as documents_router
    from api.routes.evaluate import router as evaluate_router
    from api.routes.history import router as history_router
    from api.routes.metrics import router as metrics_router

    api_v1_prefix = "/api/v1"
    app.include_router(auth_router, prefix=api_v1_prefix)
    app.include_router(evaluate_router, prefix=api_v1_prefix)
    app.include_router(analytics_router, prefix=api_v1_prefix)
    app.include_router(documents_router, prefix=api_v1_prefix)
    app.include_router(metrics_router, prefix=api_v1_prefix)
    app.include_router(alerts_router, prefix=api_v1_prefix)
    app.include_router(history_router, prefix=api_v1_prefix)
    app.include_router(admin_router, prefix=api_v1_prefix)

    logger.info("routers_registered", prefix=api_v1_prefix)

    return app


# ─── Application instance ─────────────────────────────────────────────────────
app = create_app()
