from prometheus_client import Counter

BACKEND_ERRORS = Counter(
    "vg_backend_errors_total",
    "后端调用失败次数（Milvus / ES / embedding）",
    ["backend"],
)


def record_backend_error(backend: str) -> None:
    BACKEND_ERRORS.labels(backend).inc()
