"""Schwab auth status + manual token reload (v-schwab-auth-monitor-2026-12-07).

  POST /api/schwab/reload-token   load a re-issued token file into the
                                  running client, then verify it at Schwab

`status_fields()` supplies the `schwab_*` keys of `/api/status`.

The bot reloads a new token on its own after a refresh failure
(core/schwab_auth_monitor.py); the endpoint is the manual trigger, e.g.
after re-authenticating BEFORE the old token has expired. Bearer auth is
enforced by `APIAuthMiddleware` like every `/api/*` route. Registered via
register(app) in api/routes.py.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from fastapi import FastAPI

from core.provider_calls import broker_call

logger = logging.getLogger("TradingBot")

VERIFY_TIMEOUT_SEC = 8.0
#: Each reload request makes one outbound Schwab call; keep a loop from
#: burning Schwab's rate limit.
MIN_REQUEST_INTERVAL_SEC = 5.0
RESTART_REQUIRED_MSG = (
    "token loaded, but this process started without a working Schwab "
    "connection (no account resolved) — restart the bot to reconnect"
)

_NO_ENGINE_FIELDS: Dict[str, Any] = {
    "schwab_connected": False,
    "schwab_auth_ok": False,
    "schwab_auth_failed": False,
    "schwab_auth_error": None,
    "schwab_auth_failed_since": None,
    "schwab_token_expires_at": None,
}


def _engine() -> Any:
    import api.routes as routes

    return routes.trading_engine


def _envelope(success: bool, data: Optional[dict], error: Optional[str]) -> dict:
    return {"success": success, "data": data, "error": error}


def status_fields(engine: Any) -> Dict[str, Any]:
    """`schwab_*` keys for `/api/status`.

    Never raises: scripts/bot_watchdog.sh parses that endpoint.
    `schwab_auth_failed` is true only on a refresh the monitor saw rejected,
    so an engine without a monitor is never reported as failed.
    """
    if engine is None:
        return dict(_NO_ENGINE_FIELDS)
    has_client = getattr(engine, "schwab_client", None) is not None
    has_account = getattr(engine, "account_hash", None) is not None
    snapshot: Dict[str, Any] = {}
    try:
        monitor = getattr(engine, "schwab_auth", None)
        if monitor is not None:
            snapshot = monitor.snapshot()
    except Exception as exc:  # noqa: BLE001 - see docstring
        logger.warning("schwab_auth status unavailable: %s", type(exc).__name__)
        snapshot = {}
    failed = bool(snapshot.get("auth_failed", False))
    return {
        "schwab_connected": has_client and has_account and not failed,
        "schwab_auth_ok": has_client and not failed,
        "schwab_auth_failed": failed,
        "schwab_auth_error": snapshot.get("auth_error"),
        "schwab_auth_failed_since": snapshot.get("failed_since"),
        "schwab_token_expires_at": snapshot.get("token_expires_at"),
    }


async def _verify(client: Any) -> Optional[str]:
    """None when Schwab accepts the loaded token, else a short reason."""
    try:
        response = await broker_call(
            client.get_account_numbers,
            timeout=VERIFY_TIMEOUT_SEC,
            site="schwab_reload_verify",
        )
        status = response.status_code
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        logger.warning("schwab reload verify failed: %s", type(exc).__name__)
        return f"verification call failed ({type(exc).__name__})"
    if status != 200:
        return f"verification returned HTTP {status}"
    return None


class _RateLimit:
    """Allow one request per `interval` seconds (single event loop)."""

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._last: Optional[float] = None

    def allow(self) -> bool:
        now = time.monotonic()
        if self._last is not None and now - self._last < self._interval:
            return False
        self._last = now
        return True


def register(app: FastAPI, min_interval: float = MIN_REQUEST_INTERVAL_SEC) -> None:
    limiter = _RateLimit(min_interval)

    @app.post("/api/schwab/reload-token")
    async def reload_schwab_token() -> dict:
        if not limiter.allow():
            return _envelope(False, None, "too many requests — retry in a few seconds")
        engine = _engine()
        if engine is None:
            return _envelope(False, None, "engine not started")
        monitor = getattr(engine, "schwab_auth", None)
        client = getattr(engine, "schwab_client", None)
        if monitor is None or client is None:
            return _envelope(
                False, None,
                "no Schwab client in this process — restart the bot after re-auth",
            )
        try:
            result = monitor.reload_from_file(force=True)
        except Exception as exc:  # noqa: BLE001 - never 500 with internals
            logger.error("schwab reload failed: %s", type(exc).__name__)
            return _envelope(False, None, f"reload failed ({type(exc).__name__})")

        problem = await _verify(client)
        verified = problem is None
        # A token that was already dead at startup left the engine without
        # an account or a Schwab data provider; a reload cannot rebuild that.
        restart_required = getattr(engine, "account_hash", None) is None
        if verified and restart_required:
            problem = RESTART_REQUIRED_MSG
        data = {
            "reloaded": result.reloaded,
            "reason": result.reason,
            "verified": verified,
            "restart_required": restart_required,
            "auth": status_fields(engine),
        }
        logger.info(
            "schwab reload-token: reloaded=%s reason=%s verified=%s restart_required=%s",
            result.reloaded, result.reason, verified, restart_required,
        )
        return _envelope(problem is None, data, problem)
