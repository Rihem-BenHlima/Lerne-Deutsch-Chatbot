"""Per-client request limit for the chat endpoint. In memory, no extra dependency.

Each answer occupies the model for seconds, so one client sending questions in a loop would starve everyone else.
With several uvicorn workers each worker counts separately; run one worker (the default) for exact limits."""

import math
import time
from collections import deque

from fastapi import HTTPException, Request

from backend.app.core.config import settings


class RateLimiter:
    def __init__(self, limit: int, window: float, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self.hits: dict[str, deque] = {}
        self._last_sweep = clock()

    def check(self, key: str) -> float:
        """0.0 if the request is allowed (and counted), otherwise the seconds to wait."""
        now = self.clock()
        if now - self._last_sweep > self.window:
            self._sweep(now)
        queue = self.hits.setdefault(key, deque())
        while queue and now - queue[0] >= self.window:
            queue.popleft()
        if len(queue) >= self.limit:
            return self.window - (now - queue[0])
        queue.append(now)
        return 0.0

    def _sweep(self, now: float) -> None:
        for key in [k for k, q in self.hits.items() if not q or now - q[-1] >= self.window]:
            del self.hits[key]
        self._last_sweep = now


limiter = RateLimiter(settings.rate_limit_requests, settings.rate_limit_window)


def client_key(request: Request) -> str:
    if settings.trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def rate_limit(request: Request) -> None:
    if settings.rate_limit_requests <= 0:
        return
    wait = limiter.check(client_key(request))
    if wait:
        raise HTTPException(status_code=429, detail=f"Too many questions. Please wait {math.ceil(wait)} seconds.",
                            headers={"Retry-After": str(math.ceil(wait))})
