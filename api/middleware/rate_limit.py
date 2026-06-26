from dotenv import load_dotenv
load_dotenv(override=True)

import structlog
from fastapi import FastAPI
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from config.settings import get_settings

logger = structlog.get_logger()
settings = get_settings()

# Module-level limiter instance — import this in route files to apply decorators
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[f"{settings.RATE_LIMIT_PER_MINUTE}/minute"],
)


def setup_rate_limiting(app: FastAPI) -> Limiter:
    """
    Register SlowAPI middleware and error handler on the FastAPI app.
    Returns the limiter instance so callers can use @limiter.limit() in routes.
    """
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)

    logger.info(
        "rate_limiting_configured",
        default_limit=f"{settings.RATE_LIMIT_PER_MINUTE}/minute",
    )

    return limiter


def get_limiter() -> Limiter:
    """Return the module-level limiter singleton."""
    return limiter
