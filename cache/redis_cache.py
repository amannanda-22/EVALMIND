from dotenv import load_dotenv
load_dotenv(override=True)

import json
import hashlib
import logging
from typing import Optional, Dict, Any

import structlog

logger = structlog.get_logger()

_cache_manager_instance: Optional["CacheManager"] = None


class CacheManager:
    """
    Redis cache with automatic in-memory fallback.
    Lazy-initializes Redis on first use; if Redis is unavailable,
    silently falls back to an in-memory dict for the lifetime of the instance.
    """

    def __init__(self) -> None:
        self._redis_client = None
        self._redis_available: bool = False
        self._memory_store: Dict[str, str] = {}
        self._hits: int = 0
        self._misses: int = 0
        self._initialized: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        try:
            from config.settings import get_settings
            import redis

            settings = get_settings()
            if not settings.REDIS_ENABLED:
                logger.info("cache.redis_disabled", reason="REDIS_ENABLED=False, using in-memory fallback")
                return

            self._redis_client = redis.from_url(
                settings.REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            # Ping to verify connectivity
            self._redis_client.ping()
            self._redis_available = True
            logger.info("cache.redis_connected", url=settings.REDIS_URL)
        except Exception as exc:
            self._redis_available = False
            self._redis_client = None
            logger.warning("cache.redis_unavailable", error=str(exc), fallback="in-memory")

    def _default_ttl(self) -> int:
        try:
            from config.settings import get_settings
            return get_settings().CACHE_TTL_SECONDS
        except Exception:
            return 3600

    # ------------------------------------------------------------------
    # Core string operations
    # ------------------------------------------------------------------

    def get(self, key: str) -> Optional[str]:
        self._ensure_initialized()
        try:
            if self._redis_available and self._redis_client is not None:
                value = self._redis_client.get(key)
                return value  # str or None
            return self._memory_store.get(key)
        except Exception as exc:
            logger.error("cache.get_error", key=key, error=str(exc))
            return self._memory_store.get(key)

    def set(self, key: str, value: str, ttl: int = None) -> bool:
        self._ensure_initialized()
        effective_ttl = ttl if ttl is not None else self._default_ttl()
        try:
            if self._redis_available and self._redis_client is not None:
                self._redis_client.setex(key, effective_ttl, value)
                return True
            # In-memory fallback (no TTL enforcement for simplicity)
            self._memory_store[key] = value
            return True
        except Exception as exc:
            logger.error("cache.set_error", key=key, error=str(exc))
            self._memory_store[key] = value
            return True

    def delete(self, key: str) -> bool:
        self._ensure_initialized()
        try:
            if self._redis_available and self._redis_client is not None:
                self._redis_client.delete(key)
            self._memory_store.pop(key, None)
            return True
        except Exception as exc:
            logger.error("cache.delete_error", key=key, error=str(exc))
            self._memory_store.pop(key, None)
            return True

    # ------------------------------------------------------------------
    # JSON helpers
    # ------------------------------------------------------------------

    def get_json(self, key: str) -> Optional[Dict[str, Any]]:
        raw = self.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            logger.error("cache.get_json_parse_error", key=key, error=str(exc))
            return None

    def set_json(self, key: str, value: Dict[str, Any], ttl: int = None) -> bool:
        try:
            serialized = json.dumps(value, default=str)
            return self.set(key, serialized, ttl=ttl)
        except (TypeError, ValueError) as exc:
            logger.error("cache.set_json_serialize_error", key=key, error=str(exc))
            return False

    # ------------------------------------------------------------------
    # Semantic cache
    # ------------------------------------------------------------------

    @staticmethod
    def _semantic_key(question: str, context_hash: str) -> str:
        raw = question + context_hash
        return "sem:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def semantic_cache_get(self, question: str, context_hash: str) -> Optional[Dict[str, Any]]:
        key = self._semantic_key(question, context_hash)
        return self.get_json(key)

    def semantic_cache_set(self, question: str, context_hash: str, result: Dict[str, Any], ttl: int = None) -> bool:
        key = self._semantic_key(question, context_hash)
        return self.set_json(key, result, ttl=ttl)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def increment_cache_hits(self) -> None:
        self._hits += 1

    def increment_cache_misses(self) -> None:
        self._misses += 1

    def get_hit_rate(self) -> float:
        total = self._hits + self._misses
        if total == 0:
            return 0.0
        return round(self._hits / total, 4)

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def flush_all(self) -> bool:
        self._ensure_initialized()
        try:
            if self._redis_available and self._redis_client is not None:
                self._redis_client.flushdb()
            self._memory_store.clear()
            logger.info("cache.flushed")
            return True
        except Exception as exc:
            logger.error("cache.flush_error", error=str(exc))
            self._memory_store.clear()
            return True

    def health_check(self) -> bool:
        self._ensure_initialized()
        if not self._redis_available or self._redis_client is None:
            return False
        try:
            self._redis_client.ping()
            return True
        except Exception as exc:
            logger.warning("cache.health_check_failed", error=str(exc))
            return False


# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------

def get_cache_manager() -> CacheManager:
    global _cache_manager_instance
    if _cache_manager_instance is None:
        _cache_manager_instance = CacheManager()
    return _cache_manager_instance
