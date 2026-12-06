"""Limits for running the API where anyone can reach it, such as the portable
demo's optional Tailscale Funnel mode, where the frontend is anonymous.

- RequestGuard (ASGI middleware): request-body size and per-client request
  rates.
- InferenceSlots: how many inference jobs run at once.
- storage_limit_bytes / storage_usage_bytes: total size of stored studies.

Every setting is an environment variable read on each request, so the
operator (START_DEMO.bat) or a test can change it. The rate, concurrency,
pending-job and storage limits are off unless set, which keeps the existing
API-only deployment unchanged. The body-size limit is always on: by default
it only rejects early what the upload endpoint would reject anyway, before
Starlette spools a huge body to a temporary file.
"""
from __future__ import annotations

import math
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from starlette.responses import JSONResponse

from oncoscope.storage import files as filesmod

_WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_LOOPBACK = frozenset({"127.0.0.1", "::1"})
_MULTIPART_OVERHEAD = 1 << 20  # form boundaries and the small fields around one uploaded file


def env_limit(name: str) -> int | None:
    """A positive integer from the environment, or None (no limit) when the
    variable is unset, empty or 0."""
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    number = int(value)
    return number if number > 0 else None


def max_request_bytes() -> int:
    configured = env_limit("ONCOSCOPE_MAX_REQUEST_BYTES")
    return configured if configured is not None else filesmod.MAX_UPLOAD_BYTES + _MULTIPART_OVERHEAD


def client_key(scope) -> str:
    """Who a request counts against. Behind a reverse proxy on the same
    machine (tailscaled for Funnel) every request arrives from loopback, so
    with ONCOSCOPE_TRUST_LOOPBACK_PROXY=1 the last X-Forwarded-For entry is
    used instead: the one the proxy itself wrote, which a client cannot forge.
    A local browser sends no such header and keeps its own budget."""
    host = (scope.get("client") or ("unknown", 0))[0]
    if host in _LOOPBACK and os.environ.get("ONCOSCOPE_TRUST_LOOPBACK_PROXY") == "1":
        for name, value in scope.get("headers") or ():
            if name == b"x-forwarded-for":
                forwarded = value.decode("latin-1").split(",")[-1].strip()
                if forwarded:
                    return forwarded
    return host


class _TokenBuckets:
    """One bucket per client: holds up to `per_minute` tokens and refills at
    per_minute / 60 tokens a second, so a burst of a full minute's budget is
    allowed (opening a page fetches dozens of files at once) but the
    sustained rate is bounded."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last update)

    def take(self, key: str, per_minute: int) -> float:
        """Spends one token. Returns 0 if allowed, else the seconds until one
        is available."""
        now = time.monotonic()
        rate = per_minute / 60.0
        with self._lock:
            tokens, last = self._buckets.get(key, (float(per_minute), now))
            tokens = min(float(per_minute), tokens + (now - last) * rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                return 0.0
            self._buckets[key] = (tokens, now)
            if len(self._buckets) > 10_000:
                self._forget_idle(now)
            return (1.0 - tokens) / rate

    def _forget_idle(self, now: float) -> None:
        # A bucket idle for ten minutes is full again; dropping it changes nothing.
        for key in [k for k, (_, last) in self._buckets.items() if now - last > 600]:
            del self._buckets[key]


class RequestGuard:
    """ASGI middleware, placed inside CORS so its 413 and 429 responses carry
    CORS headers, and outside everything else so a rejected request costs
    nothing.

    - Body size: a Content-Length above max_request_bytes() is refused before
      any of the body is read; a body without Content-Length (chunked) is
      counted while the endpoint reads it and stopped at the limit.
    - Rates (ONCOSCOPE_RATE_LIMIT_PER_MINUTE for every request,
      ONCOSCOPE_WRITE_RATE_LIMIT_PER_MINUTE additionally for POST, PUT,
      PATCH and DELETE): 429 with Retry-After once a client's bucket is
      empty."""

    def __init__(self, app) -> None:
        self.app = app
        self._all = _TokenBuckets()
        self._writes = _TokenBuckets()

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = max_request_bytes()
        declared = _content_length(scope)
        if declared is not None and declared > limit:
            await _reject(scope, receive, send, 413, f"request body of {declared} bytes exceeds this server's {limit} byte limit")
            return

        key = client_key(scope)
        wait = 0.0
        per_minute = env_limit("ONCOSCOPE_RATE_LIMIT_PER_MINUTE")
        if per_minute is not None:
            wait = self._all.take(key, per_minute)
        write_per_minute = env_limit("ONCOSCOPE_WRITE_RATE_LIMIT_PER_MINUTE")
        if not wait and write_per_minute is not None and scope["method"] in _WRITE_METHODS:
            wait = self._writes.take(key, write_per_minute)
        if wait:
            retry_after = max(1, math.ceil(wait))
            await _reject(scope, receive, send, 429, f"too many requests from this client; retry in {retry_after} s",
                          headers={"Retry-After": str(retry_after)})
            return

        received = 0
        over_limit = False
        app_responded = False
        answered = False  # this guard has sent the 413 itself

        async def receive_within_limit():
            # Past the limit, answer 413 here and show the app a client that
            # disconnected. Raising instead does not work: the API-key
            # middleware (a BaseHTTPMiddleware) reads the body inside a task
            # group, which wraps the exception in an ExceptionGroup, and
            # FastAPI turns that into a 400.
            nonlocal received, over_limit, answered
            if over_limit:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    over_limit = True
                    if not app_responded:
                        answered = True
                        await _reject(scope, receive, send, 413, f"request body exceeds this server's {limit} byte limit")
                    return {"type": "http.disconnect"}
            return message

        async def send_unless_answered(message):
            # Once the 413 is sent, whatever the app answers to the
            # disconnect is dropped.
            nonlocal app_responded
            if answered:
                return
            if message["type"] == "http.response.start":
                app_responded = True
            await send(message)

        try:
            await self.app(scope, receive_within_limit, send_unless_answered)
        except Exception:
            # After the 413 the app only sees a client that went away; an
            # error from that is expected, and the client has its answer.
            if not answered:
                raise


def _content_length(scope) -> int | None:
    for name, value in scope.get("headers") or ():
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


async def _reject(scope, receive, send, status: int, detail: str, headers: dict | None = None) -> None:
    await JSONResponse(status_code=status, content={"detail": detail}, headers=headers)(scope, receive, send)


class InferenceSlots:
    """At most ONCOSCOPE_MAX_CONCURRENT_INFERENCE jobs run inference at once;
    the others wait (their status stays "queued"). On a CPU-only machine one
    inference already uses every core, so running several at once only
    multiplies memory use. The limit is read while waiting, so changing it
    takes effect within a second."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._running = 0

    @contextmanager
    def slot(self):
        with self._condition:
            while True:
                limit = env_limit("ONCOSCOPE_MAX_CONCURRENT_INFERENCE")
                if limit is None or self._running < limit:
                    break
                self._condition.wait(timeout=1.0)
            self._running += 1
        try:
            yield
        finally:
            with self._condition:
                self._running -= 1
                self._condition.notify_all()


def pending_job_limit() -> int | None:
    """Most jobs that may be queued or running at once
    (ONCOSCOPE_MAX_PENDING_JOBS); a submission beyond it gets 503."""
    return env_limit("ONCOSCOPE_MAX_PENDING_JOBS")


def storage_limit_bytes() -> int | None:
    return env_limit("ONCOSCOPE_MAX_STORAGE_BYTES")


def storage_usage_bytes(root: Path) -> int:
    total = 0
    for directory, _, names in os.walk(root):
        for name in names:
            try:
                total += os.stat(os.path.join(directory, name)).st_size
            except OSError:  # removed while walking
                pass
    return total
