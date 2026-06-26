from dotenv import load_dotenv
load_dotenv(override=True)

from typing import Optional, Dict, Any

import structlog

logger = structlog.get_logger()

_metrics: Optional[Dict[str, Any]] = None
_prometheus_available: bool = False


def _try_import_prometheus() -> bool:
    global _prometheus_available
    try:
        import prometheus_client  # noqa: F401
        _prometheus_available = True
    except ImportError:
        _prometheus_available = False
        logger.warning("prometheus.unavailable", reason="prometheus_client not installed; metrics are no-ops")
    return _prometheus_available


def get_metrics() -> Dict[str, Any]:
    """
    Lazy singleton that creates all Prometheus metric objects on first call.
    Returns an empty dict if prometheus_client is not available.
    """
    global _metrics
    if _metrics is not None:
        return _metrics

    if not _try_import_prometheus():
        _metrics = {}
        return _metrics

    try:
        from prometheus_client import Counter, Histogram, Gauge, REGISTRY

        def _safe_counter(name, doc, labels=None):
            try:
                if labels:
                    return Counter(name, doc, labels)
                return Counter(name, doc)
            except ValueError:
                # Already registered (e.g. during testing with module reloads)
                return REGISTRY._names_to_collectors.get(name)

        def _safe_histogram(name, doc, labels=None, buckets=None):
            kwargs = {}
            if buckets:
                kwargs["buckets"] = buckets
            try:
                if labels:
                    return Histogram(name, doc, labels, **kwargs)
                return Histogram(name, doc, **kwargs)
            except ValueError:
                return REGISTRY._names_to_collectors.get(name)

        def _safe_gauge(name, doc):
            try:
                return Gauge(name, doc)
            except ValueError:
                return REGISTRY._names_to_collectors.get(name)

        _metrics = {
            "requests_total": _safe_counter(
                "evalmind_requests_total",
                "Total HTTP requests",
                ["method", "endpoint", "status_code"],
            ),
            "request_duration_seconds": _safe_histogram(
                "evalmind_request_duration_seconds",
                "HTTP request duration in seconds",
                ["method", "endpoint"],
                buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
            ),
            "evaluation_duration_seconds": _safe_histogram(
                "evalmind_evaluation_duration_seconds",
                "Time taken to complete a full evaluation pipeline",
                buckets=[1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0],
            ),
            "evaluations_total": _safe_counter(
                "evalmind_evaluations_total",
                "Total number of evaluations completed",
                ["status"],
            ),
            "confidence_score": _safe_histogram(
                "evalmind_confidence_score",
                "Distribution of confidence scores (0-100)",
                buckets=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            ),
            "cache_hits_total": _safe_counter(
                "evalmind_cache_hits_total",
                "Total number of cache hits",
            ),
            "cache_misses_total": _safe_counter(
                "evalmind_cache_misses_total",
                "Total number of cache misses",
            ),
            "active_users": _safe_gauge(
                "evalmind_active_users",
                "Number of currently active users",
            ),
            "errors_total": _safe_counter(
                "evalmind_errors_total",
                "Total number of application errors",
                ["error_type"],
            ),
            "cost_usd_total": _safe_counter(
                "evalmind_cost_usd_total",
                "Total USD cost of LLM API calls",
            ),
        }
        logger.info("prometheus.metrics_initialized")
    except Exception as exc:
        logger.error("prometheus.init_error", error=str(exc))
        _metrics = {}

    return _metrics


# ------------------------------------------------------------------
# Public recording functions — all are no-ops if prometheus unavailable
# ------------------------------------------------------------------

def record_request(method: str, endpoint: str, status_code: int, duration: float) -> None:
    try:
        m = get_metrics()
        if not m:
            return
        m["requests_total"].labels(
            method=method, endpoint=endpoint, status_code=str(status_code)
        ).inc()
        m["request_duration_seconds"].labels(method=method, endpoint=endpoint).observe(duration)
    except Exception as exc:
        logger.debug("prometheus.record_request_error", error=str(exc))


def record_evaluation(duration: float, confidence: float, status: str = "success") -> None:
    try:
        m = get_metrics()
        if not m:
            return
        m["evaluation_duration_seconds"].observe(duration)
        m["evaluations_total"].labels(status=status).inc()
        m["confidence_score"].observe(confidence)
    except Exception as exc:
        logger.debug("prometheus.record_evaluation_error", error=str(exc))


def record_cache_hit() -> None:
    try:
        m = get_metrics()
        if not m:
            return
        m["cache_hits_total"].inc()
    except Exception as exc:
        logger.debug("prometheus.record_cache_hit_error", error=str(exc))


def record_cache_miss() -> None:
    try:
        m = get_metrics()
        if not m:
            return
        m["cache_misses_total"].inc()
    except Exception as exc:
        logger.debug("prometheus.record_cache_miss_error", error=str(exc))


def record_error(error_type: str) -> None:
    try:
        m = get_metrics()
        if not m:
            return
        m["errors_total"].labels(error_type=error_type).inc()
    except Exception as exc:
        logger.debug("prometheus.record_error_error", error=str(exc))


def record_cost(cost_usd: float) -> None:
    try:
        m = get_metrics()
        if not m:
            return
        m["cost_usd_total"].inc(cost_usd)
    except Exception as exc:
        logger.debug("prometheus.record_cost_error", error=str(exc))


def set_active_users(count: int) -> None:
    try:
        m = get_metrics()
        if not m:
            return
        m["active_users"].set(count)
    except Exception as exc:
        logger.debug("prometheus.set_active_users_error", error=str(exc))
