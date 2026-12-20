"""
API key authentication and rate limiting.

* ``/v1/*`` requires a key from ``api.api_keys`` when ``api.require_api_key``.
* Admin operations (``/v1/admin/*``, worker trigger, experiment reset) require a
  key from ``api.admin_api_keys`` when that list is non-empty, otherwise any
  valid client key.
* Keys are accepted in the configured header (default ``X-API-Key``) or as
  ``Authorization: Bearer <key>`` (what the OpenAI SDK sends).
* Rate limiting is a fixed one-minute window per key (or client IP), in process.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from livemodels.config import APIConfig

ADMIN_POST_SUFFIXES = ("/reset",)
ADMIN_EXACT = {"/v1/worker/trigger"}


def is_admin_path(path: str, method: str) -> bool:
    if path.startswith("/v1/admin/"):
        return True
    if method == "POST" and (path in ADMIN_EXACT or path.endswith(ADMIN_POST_SUFFIXES)):
        return path.startswith("/v1/")
    return False


def _matches(candidate: str | None, keys: list[str]) -> bool:
    if not candidate:
        return False
    # Constant-time compare against every key (no early exit on match).
    found = False
    for key in keys:
        found |= hmac.compare_digest(candidate.encode(), key.encode())
    return found


def extract_api_key(request: Request, header: str) -> str | None:
    key = request.headers.get(header, "").strip()
    if key:
        return key
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


class RateLimiter:
    """Fixed-window per-identity limiter (single process)."""

    def __init__(self, per_minute: int, max_identities: int = 10_000) -> None:
        self.per_minute = per_minute
        self.max_identities = max_identities
        self._counts: dict[str, tuple[int, int]] = {}
        self._lock = asyncio.Lock()

    async def hit(self, identity: str) -> tuple[bool, int]:
        """Returns (allowed, remaining)."""
        window = int(time.time() // 60)
        async with self._lock:
            w, count = self._counts.get(identity, (window, 0))
            if w != window:
                w, count = window, 0
            if count >= self.per_minute:
                return False, 0
            count += 1
            self._counts[identity] = (w, count)
            if len(self._counts) > self.max_identities:
                for key in [k for k, (kw, _) in self._counts.items() if kw < window][:1000]:
                    self._counts.pop(key, None)
            return True, self.per_minute - count


def install_security(app: FastAPI, api: APIConfig) -> None:
    limiter = RateLimiter(api.rate_limit_requests_per_minute) if api.rate_limit_enabled else None
    admin_keys = api.admin_api_keys or api.api_keys

    def identity(request: Request, key: str | None) -> str:
        # Only *validated* keys get their own bucket (otherwise a client could mint a
        # fresh bucket per request by sending random keys); hash the full key.
        if key and _matches(key, api.api_keys + api.admin_api_keys):
            return "key:" + hashlib.sha256(key.encode()).hexdigest()[:16]
        if api.trust_x_forwarded_for:
            forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            if forwarded:
                return f"ip:{forwarded}"
        return f"ip:{request.client.host if request.client else 'unknown'}"

    @app.middleware("http")
    async def _security(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        if not path.startswith("/v1/"):
            return await call_next(request)
        key = extract_api_key(request, api.api_key_header)
        if is_admin_path(path, request.method):
            if (api.require_api_key or api.admin_api_keys) and not _matches(key, admin_keys):
                return JSONResponse(status_code=401, content={"detail": "Admin key required"})
        elif api.require_api_key and not _matches(key, api.api_keys + api.admin_api_keys):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})

        if limiter is None:
            return await call_next(request)
        allowed, remaining = await limiter.hit(identity(request, key))
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded"},
                headers={"Retry-After": "60"},
            )
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limiter.per_minute)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
