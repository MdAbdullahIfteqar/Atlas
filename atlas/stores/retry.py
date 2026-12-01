"""Retry transient vector-store errors (a restarting node, a dropped connection).

    rows = call_with_retry(client.search, collection, data=...)   # 3 attempts by default

Exponential backoff: base_delay_s, then 2x, 4x ... Only transient errors are retried
(connection, timeout, "unavailable"); a bad query fails at once.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")
TRANSIENT_NAMES = {"OperationalError", "InterfaceError", "MilvusUnavailableException"}
TRANSIENT_WORDS = ("unavailable", "connection", "connect", "timed out", "timeout", "deadline")


def is_transient(exc: BaseException) -> bool:
    """Connection-ish errors worth retrying; programming errors are not."""
    if isinstance(exc, ConnectionError | TimeoutError):
        return True
    if any(c.__name__ in TRANSIENT_NAMES for c in type(exc).__mro__):
        return True
    if type(exc).__name__ == "MilvusException":  # pymilvus wraps gRPC errors with a message
        return any(w in str(exc).lower() for w in TRANSIENT_WORDS)
    return False


def call_with_retry(
    fn: Callable[..., T], *args: Any, attempts: int = 3, base_delay_s: float = 0.2, **kwargs: Any
) -> T:
    """fn(*args, **kwargs), retried on transient errors (attempts in total)."""
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == attempts or not is_transient(exc):
                raise
            delay = base_delay_s * 2 ** (attempt - 1)
            log.warning(
                "transient store error (%s), retry %d/%d in %.1fs",
                exc,
                attempt,
                attempts - 1,
                delay,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")
