"""Schwab auth health + in-place token reload (v-schwab-auth-monitor-2026-12-07).

WHY
On 2026-12-07 the 7-day Schwab refresh token expired at 07:20 ET. Every
Schwab call failed for two hours while `/api/status` said
`schwab_connected: true` and the watchdog logged "health ok"; and after the
operator re-ran `reauth_schwab.py` the running bot kept using the dead
in-memory token until it was restarted.

WHAT
`SchwabAuthMonitor` wraps one schwab-py client and

  * observes every token refresh through authlib's `refresh_token_response`
    hook (the single choke point all Schwab calls share), recording whether
    auth currently works;
  * on a refresh failure looks at the token file (at most once every
    `reload_min_interval` seconds) and, when it holds a NEWER token, loads it
    into the EXISTING client. Every component holding a reference to the
    client keeps working — nothing is re-created. (Exception: if the token
    was already dead when the bot STARTED, the engine never resolved its
    account and fell back to simulation data; that still needs a restart —
    `/api/status` shows it as `schwab_connected: false`.);
  * guards the client's token write so a still-valid old token refreshed in
    memory never overwrites a re-issued token on disk.

The reload touches three attributes of schwab-py 1.5.x / authlib:
`client.session.token`, `client.token_metadata.token` and
`client.token_metadata.creation_timestamp`. If a future version drops them
`reload_from_file` reports `client_unsupported` instead of raising
(tests/core/test_schwab_auth_monitor.py pins them).

Token contents are never logged or exposed by `snapshot()`.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import parse_qs

from core.token_health import refresh_expiry

logger = logging.getLogger("TradingBot")

REFRESH_HOOK = "refresh_token_response"
DEFAULT_RELOAD_MIN_INTERVAL_SEC = 15.0
_AUTH_FAILURE_STATUSES = frozenset({400, 401})
_REQUIRED_TOKEN_KEYS = ("access_token", "refresh_token")
_ERROR_CODE_RE = re.compile(r"[^a-z0-9_]")
_MAX_ERROR_CODE_LEN = 64


@dataclass(frozen=True)
class ReloadResult:
    """Outcome of one `reload_from_file` attempt."""

    reloaded: bool
    reason: str


@dataclass(frozen=True)
class _AuthState:
    failed_since: Optional[float] = None
    failure_count: int = 0
    error: Optional[str] = None
    last_reload_at: Optional[float] = None
    last_reload_attempt_at: Optional[float] = None


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def _error_code(status: int, body: Any) -> str:
    """A short, log-safe error code. Never echoes free-form provider text."""
    if isinstance(body, dict):
        if "invalid_grant" in str(body.get("error_description", "")):
            return "invalid_grant"
        raw = body.get("error")
        if isinstance(raw, str) and raw:
            return _ERROR_CODE_RE.sub("_", raw.lower())[:_MAX_ERROR_CODE_LEN]
    return f"http_{status}"


class SchwabAuthMonitor:
    """Tracks Schwab auth health for one client and reloads a re-issued token."""

    def __init__(
        self,
        client: Any,
        token_path: Path,
        *,
        reload_min_interval: float = DEFAULT_RELOAD_MIN_INTERVAL_SEC,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._client = client
        self._token_path = Path(token_path)
        self._reload_min_interval = float(reload_min_interval)
        self._clock = clock
        self._lock = threading.RLock()
        self._state = _AuthState()

    # ── wiring ────────────────────────────────────────────────────────

    def install(self) -> bool:
        """Register the refresh hook and the guarded token write.

        Returns False (and logs) when the client does not look like a
        schwab-py client; never raises — auth monitoring must not be able
        to stop the engine from starting.
        """
        try:
            session = self._client.session
            session.register_compliance_hook(REFRESH_HOOK, self._on_refresh_response)
            original_write = session.update_token
            if callable(original_write):
                session.update_token = self._guarded_write(original_write)
            return True
        except Exception as exc:  # noqa: BLE001 - see docstring
            logger.warning(
                "schwab_auth: monitor not installed (%s: %s)", type(exc).__name__, exc
            )
            return False

    # ── observation ───────────────────────────────────────────────────

    def _on_refresh_response(self, resp: Any) -> Any:
        """authlib `refresh_token_response` hook. Always returns `resp`.

        Runs synchronously on whichever thread made the Schwab call.
        """
        try:
            self._observe(resp)
        except Exception as exc:  # noqa: BLE001 - a hook must never break a call
            logger.warning("schwab_auth: hook error (%s)", type(exc).__name__)
        return resp

    def _observe(self, resp: Any) -> None:
        status = getattr(resp, "status_code", None)
        if not isinstance(status, int):
            return
        if status == 200:
            self._mark_ok()
            return
        if status not in _AUTH_FAILURE_STATUSES:
            return  # 5xx / 429: transient, not an auth verdict
        if self._is_stale_request(resp):
            logger.info("schwab_auth: ignoring refresh failure of a superseded token")
            return
        try:
            body = resp.json()
        except Exception:  # noqa: BLE001 - non-JSON error body
            body = None
        # Reload first: when a re-issued token is already on disk the
        # failure is over before anyone needs to be alerted.
        if self._reload_after_failure():
            return
        self._mark_failed(_error_code(status, body))

    def _is_stale_request(self, resp: Any) -> bool:
        """True when the failed refresh used a token we have since replaced."""
        try:
            content = resp.request.content
            if isinstance(content, bytes):
                content = content.decode("utf-8", "replace")
            sent = parse_qs(content).get("refresh_token", [None])[0]
            current = self._client.session.token.get("refresh_token")
        except Exception:  # noqa: BLE001 - cannot tell: treat as current
            return False
        return bool(sent) and bool(current) and sent != current

    def _mark_ok(self) -> None:
        with self._lock:
            was_failed = self._state.failed_since is not None
            self._state = replace(
                self._state, failed_since=None, failure_count=0, error=None
            )
        if was_failed:
            logger.info("schwab_auth: token refresh succeeded — auth recovered")

    def _mark_failed(self, error: str) -> None:
        with self._lock:
            first = self._state.failed_since is None
            self._state = replace(
                self._state,
                failed_since=self._clock() if first else self._state.failed_since,
                failure_count=self._state.failure_count + 1,
                error=error,
            )
        if first:
            logger.error(
                "schwab_auth: TOKEN REFRESH REJECTED (%s). Schwab calls will fail "
                "until a new token is issued. OPERATOR ACTION REQUIRED: run "
                "reauth_schwab.py — the bot loads the new token automatically.",
                error,
            )

    def _reload_after_failure(self) -> bool:
        """Rate-limited reload attempt. True when a newer token was loaded."""
        with self._lock:
            now = self._clock()
            last = self._state.last_reload_attempt_at
            if last is not None and now - last < self._reload_min_interval:
                return False
            self._state = replace(self._state, last_reload_attempt_at=now)
        return self.reload_from_file(force=True).reloaded

    # ── reload ────────────────────────────────────────────────────────

    def _read_file(self) -> Tuple[Optional[float], Optional[Dict[str, Any]], str]:
        """(creation_timestamp, token, reason). Token is None unless usable."""
        try:
            with self._token_path.open("r") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            # Missing, or caught half-written (schwab-py writes non-atomically).
            return None, None, "unreadable"
        if not isinstance(data, dict):
            return None, None, "malformed"
        ts = data.get("creation_timestamp")
        token = data.get("token")
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            return None, None, "malformed"
        if not isinstance(token, dict) or any(
            not isinstance(token.get(key), str) or not token.get(key)
            for key in _REQUIRED_TOKEN_KEYS
        ):
            return None, None, "malformed"
        return ts, token, "ok"

    def _loaded_creation_ts(self) -> Optional[float]:
        ts = getattr(getattr(self._client, "token_metadata", None), "creation_timestamp", None)
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            return None
        return ts

    def reload_from_file(self, force: bool = False) -> ReloadResult:
        """Load the token file into the existing client if it is newer.

        `force=True` skips the rate limit only; a file that is unreadable,
        malformed or not newer than the loaded token is never loaded.
        """
        with self._lock:
            now = self._clock()
            if not force:
                last = self._state.last_reload_attempt_at
                if last is not None and now - last < self._reload_min_interval:
                    return ReloadResult(False, "throttled")
                self._state = replace(self._state, last_reload_attempt_at=now)

            metadata = getattr(self._client, "token_metadata", None)
            session = getattr(self._client, "session", None)
            if (
                metadata is None
                or session is None
                or not hasattr(metadata, "creation_timestamp")
                or not hasattr(metadata, "token")
                or not hasattr(session, "token")
            ):
                logger.error(
                    "schwab_auth: cannot reload — client lacks the expected "
                    "token attributes (schwab-py changed?). Restart required."
                )
                return ReloadResult(False, "client_unsupported")

            file_ts, token, reason = self._read_file()
            if token is None or file_ts is None:
                return ReloadResult(False, reason)
            loaded_ts = self._loaded_creation_ts()
            if loaded_ts is not None and file_ts <= loaded_ts:
                return ReloadResult(False, "not_newer")

            self._redact(token)
            # Metadata first: the next token write wraps with this timestamp.
            metadata.creation_timestamp = file_ts
            metadata.token = token
            session.token = token
            self._state = replace(
                self._state,
                failed_since=None,
                failure_count=0,
                error=None,
                last_reload_at=now,
            )
        logger.info(
            "schwab_auth: loaded re-issued token from %s (created %s) into the "
            "running client — no restart needed",
            self._token_path.name, _iso(file_ts),
        )
        return ReloadResult(True, "reloaded")

    @staticmethod
    def _redact(token: Dict[str, Any]) -> None:
        """Keep the new token out of schwab-py's debug logs (best effort)."""
        try:
            from schwab.debug import register_redactions

            register_redactions(token)
        except Exception as exc:  # noqa: BLE001 - redaction is best effort
            logger.debug("schwab_auth: register_redactions unavailable (%s)", type(exc).__name__)

    # ── guarded write ─────────────────────────────────────────────────

    def _guarded_write(self, original: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap the client's token write: never overwrite a newer token on disk."""

        def write(token: Any, *args: Any, **kwargs: Any) -> Any:
            # The lock spans check AND write so a reload cannot slip in
            # between them (RLock: the nested reload re-enters safely).
            with self._lock:
                file_ts, file_token, _ = self._read_file()
                loaded_ts = self._loaded_creation_ts()
                if (
                    file_token is not None
                    and file_ts is not None
                    and loaded_ts is not None
                    and file_ts > loaded_ts
                ):
                    logger.warning(
                        "schwab_auth: token file holds a newer token (created "
                        "%s) — not overwriting it; loading it instead",
                        _iso(file_ts),
                    )
                    self.reload_from_file(force=True)
                    return None
                return original(token, *args, **kwargs)

        return write

    # ── status ────────────────────────────────────────────────────────

    def snapshot(self) -> Dict[str, Any]:
        """Auth state for `/api/status`. Contains no token material."""
        with self._lock:
            state = self._state
        loaded_ts = self._loaded_creation_ts()
        failed = state.failed_since is not None
        return {
            "auth_ok": not failed,
            "auth_failed": failed,
            "auth_error": state.error,
            "failed_since": _iso(state.failed_since),
            "failure_count": state.failure_count,
            "loaded_creation_ts": loaded_ts,
            "token_expires_at": (
                refresh_expiry(loaded_ts).isoformat(timespec="seconds")
                if loaded_ts is not None else None
            ),
            "last_reload_at": _iso(state.last_reload_at),
        }
