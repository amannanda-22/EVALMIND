from dotenv import load_dotenv
load_dotenv(override=True)

from fastapi import Query

from database.connection import get_db  # noqa: F401 — re-exported
from api.auth.utils import (  # noqa: F401 — re-exported
    get_current_user,
    get_current_active_user,
    require_admin,
)


def get_cache():
    from cache.redis_cache import get_cache_manager
    return get_cache_manager()


def get_evaluator_dep():
    from evaluator.core_evaluator import get_evaluator
    return get_evaluator()


class PaginationParams:
    def __init__(
        self,
        page: int = Query(1, ge=1, description="Page number (1-based)"),
        per_page: int = Query(20, ge=1, le=100, description="Items per page"),
    ):
        self.page = page
        self.per_page = per_page
        self.offset = (page - 1) * per_page
