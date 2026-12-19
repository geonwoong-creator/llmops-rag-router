import os
from contextlib import contextmanager
from typing import Any, Iterator
from langfuse import Langfuse, propagate_attributes

_client: Langfuse | None = None
_initialized = False


def _has_credentials() -> bool:
    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    return bool(
        pk
        and sk
        and "your-public-key" not in pk
        and "your-secret-key" not in sk
    )


def get_langfuse_client() -> Langfuse | None:
    global _client, _initialized
    if _initialized:
        return _client

    _initialized = True
    if not _has_credentials():
        return None

    try:
        _client = Langfuse(
            public_key=os.getenv("LANGFUSE_PUBLIC_KEY", "").strip(),
            secret_key=os.getenv("LANGFUSE_SECRET_KEY", "").strip(),
            base_url=os.getenv("LANGFUSE_BASE_URL", "https://us.cloud.langfuse.com").strip(),
            environment=os.getenv("APP_ENV", "local"),
        )
    except Exception as exc:
        print(f"[observability] Langfuse init failed (continuing without tracing): {exc}")
        _client = None

    return _client


@contextmanager
def observe_operation(
    name: str,
    *,
    as_type: str = "span",
    input_data: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[None]:
    client = get_langfuse_client()
    if client is None:
        yield
        return

    with client.start_as_current_observation(
        name=name,
        as_type=as_type,
        input=input_data,
        metadata=metadata,
    ):
        yield


@contextmanager
def trace_attributes(
    *,
    trace_name: str,
    tags: list[str] | None = None,
    environment: str | None = None,
) -> Iterator[None]:
    client = get_langfuse_client()
    if client is None:
        yield
        return

    with propagate_attributes(
        trace_name=trace_name,
        tags=tags,
        environment=environment,
    ):
        yield


def update_span(
    *,
    output: Any | None = None,
    metadata: dict[str, Any] | None = None,
    version: str | None = None,
    level: str | None = None,
    status_message: str | None = None,
) -> None:
    client = get_langfuse_client()
    if client is None:
        return
    try:
        client.update_current_span(
            output=output,
            metadata=metadata,
            version=version,
            level=level,
            status_message=status_message,
        )
    except Exception as exc:
        print(f"[observability] update_current_span failed: {exc}")


def update_generation(
    *,
    input_data: Any | None = None,
    output: Any | None = None,
    model: str | None = None,
    version: str | None = None,
    usage_details: dict[str, int] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    client = get_langfuse_client()
    if client is None:
        return
    try:
        client.update_current_generation(
            input=input_data,
            output=output,
            model=model,
            version=version,
            usage_details=usage_details,
            metadata=metadata,
        )
    except Exception as exc:
        print(f"[observability] update_current_generation failed: {exc}")


def shutdown_langfuse() -> None:
    global _client, _initialized
    if _client is not None:
        try:
            _client.flush()
            _client.shutdown()
        except Exception as exc:
            print(f"[observability] Langfuse shutdown failed: {exc}")
    _client = None
    _initialized = False
