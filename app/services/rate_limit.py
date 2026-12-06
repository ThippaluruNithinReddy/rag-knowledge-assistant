"""
This file limits how often one client can call the expensive endpoints.

Why it exists:
The server's own Gemini and Groq keys pay for every upload and question. Without
a limit, anyone could use up the quota. This is a simple in-memory limiter: it is
per server instance and resets on restart, which is enough to stop accidental
or casual abuse of a small demo. It is not a defence against a determined attacker.
"""

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status


def client_identifier(request: Request) -> str:
    """
    Identify the caller. Behind a proxy such as Render, the first address in
    X-Forwarded-For is the original client. A caller can fake this header, so
    treat the limit as best effort.
    """
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()

    return request.client.host if request.client else "unknown"


class RateLimiter:
    """
    Allow at most `max_requests` per client in a sliding `window_seconds` window.

    Use it as a FastAPI dependency: `dependencies=[Depends(RateLimiter(10))]`.
    """

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def __call__(self, request: Request) -> None:
        client = client_identifier(request)
        now = time.monotonic()

        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] > self.window_seconds:
                hits.popleft()

            if len(hits) >= self.max_requests:
                retry_after = int(self.window_seconds - (now - hits[0])) + 1
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        "Too many requests. Please wait "
                        f"{retry_after} seconds and try again."
                    ),
                    headers={"Retry-After": str(retry_after)},
                )

            hits.append(now)

            # Forget clients that have gone quiet, so memory does not grow forever.
            if len(self._hits) > 5000:
                for key in [k for k, v in self._hits.items() if not v]:
                    del self._hits[key]
