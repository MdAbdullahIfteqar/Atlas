"""Token-bucket rate limits per (role, tool), stored in Redis so every API replica shares them.

    limiter = RateLimiter(redis)
    limiter.allow("publisher", "atlas-slack__post_message", "5/hour")   # True / False

A bucket holds up to <count> tokens and refills at count/period per second; each call takes
one. The read-refill-take step runs in a Redis transaction (WATCH/MULTI), so two replicas can't
both take the last token.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import time
from typing import Any

PERIODS = {"second": 1, "minute": 60, "hour": 3600, "day": 86_400}


def parse_limit(limit: str) -> tuple[int, float]:
    """ "5/hour" -> (capacity 5, refill 5/3600 tokens per second)."""
    count, _, period = limit.partition("/")
    capacity = int(count)
    return capacity, capacity / PERIODS[period.strip()]


class RateLimiter:
    """Token buckets in Redis (hash rl:<role>:<tool> = {tokens, ts})."""

    def __init__(self, redis: Any, clock: Any = time.time) -> None:
        self.r, self.clock = redis, clock

    def allow(self, role: str, tool: str, limit: str) -> bool:
        """Take one token if there is one."""
        from redis.exceptions import WatchError

        capacity, rate = parse_limit(limit)
        key = f"rl:{role}:{tool}"
        while True:
            with self.r.pipeline() as pipe:
                try:
                    pipe.watch(key)
                    state = pipe.hgetall(key)
                    now = self.clock()
                    tokens = float(state.get(b"tokens", capacity)) if state else float(capacity)
                    last = float(state.get(b"ts", now)) if state else now
                    tokens = min(capacity, tokens + (now - last) * rate)
                    ok = tokens >= 1
                    pipe.multi()
                    pipe.hset(key, mapping={"tokens": tokens - 1 if ok else tokens, "ts": now})
                    pipe.expire(key, int(capacity / rate) + 60)
                    pipe.execute()
                    return ok
                except WatchError:  # another replica changed the bucket: try again
                    continue
