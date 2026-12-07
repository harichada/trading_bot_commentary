"""`/api/status` Schwab auth fields + POST /api/schwab/reload-token.

v-schwab-auth-monitor-2026-12-07.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.routes as routes
import api.schwab_auth_api as schwab_auth_api
from core.models import TradingMode
from core.schwab_auth_monitor import ReloadResult


class _Monitor:
    def __init__(self, failed: bool = False, reload: ReloadResult | None = None) -> None:
        self.failed = failed
        self.reload = reload or ReloadResult(True, "reloaded")
        self.reload_calls = []

    def snapshot(self) -> dict:
        return {
            "auth_ok": not self.failed,
            "auth_failed": self.failed,
            "auth_error": "invalid_grant" if self.failed else None,
            "failed_since": "2026-12-07T07:20:24" if self.failed else None,
            "failure_count": 3 if self.failed else 0,
            "loaded_creation_ts": 1_796_000_000,
            "token_expires_at": "2026-12-14T09:06:02",
            "last_reload_at": None,
        }

    def reload_from_file(self, force: bool = False) -> ReloadResult:
        self.reload_calls.append(force)
        return self.reload


class _Resp:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _Client:
    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code

    def get_account_numbers(self) -> _Resp:
        return _Resp(self.status_code)


def _engine(monitor=None, client=None, account_hash="hash") -> SimpleNamespace:
    return SimpleNamespace(
        is_running=True, mode=TradingMode.LIVE, positions={},
        schwab_client=client if client is not None else _Client(),
        account_hash=account_hash, schwab_auth=monitor,
        start_time=datetime.now() - timedelta(minutes=3),
    )


def _status(monkeypatch, engine) -> dict:
    monkeypatch.setattr(routes, "trading_engine", engine, raising=False)
    return asyncio.run(routes.get_bot_status())


def test_status_healthy(monkeypatch):
    body = _status(monkeypatch, _engine(_Monitor()))
    assert body["schwab_connected"] is True
    assert body["schwab_auth_ok"] is True
    assert body["schwab_auth_failed"] is False
    assert body["schwab_auth_error"] is None
    assert body["schwab_auth_failed_since"] is None
    assert body["schwab_token_expires_at"] == "2026-12-14T09:06:02"


def test_status_reports_dead_token(monkeypatch):
    body = _status(monkeypatch, _engine(_Monitor(failed=True)))
    assert body["schwab_connected"] is False
    assert body["schwab_auth_ok"] is False
    assert body["schwab_auth_failed"] is True
    assert body["schwab_auth_error"] == "invalid_grant"
    assert body["schwab_auth_failed_since"] == "2026-12-07T07:20:24"


def test_status_not_connected_without_account_hash(monkeypatch):
    """Token already dead at startup: a client object exists but nothing works."""
    body = _status(monkeypatch, _engine(_Monitor(), account_hash=None))
    assert body["schwab_connected"] is False


def test_status_without_engine(monkeypatch):
    body = _status(monkeypatch, None)
    assert body["schwab_connected"] is False
    assert body["schwab_auth_failed"] is False
    assert body["schwab_auth_ok"] is False


def test_status_without_monitor_or_with_broken_monitor_never_raises(monkeypatch):
    body = _status(monkeypatch, _engine(None))
    assert body["schwab_connected"] is True
    assert body["schwab_auth_failed"] is False

    class _Broken:
        def snapshot(self):
            raise RuntimeError("boom")

    body = _status(monkeypatch, _engine(_Broken()))
    assert body["bot_running"] is True
    assert body["schwab_auth_failed"] is False


def _app(min_interval: float = 0.0) -> FastAPI:
    """The real auth middleware + a fresh registration (own rate limiter)."""
    app = FastAPI()
    app.add_middleware(routes.APIAuthMiddleware)
    schwab_auth_api.register(app, min_interval=min_interval)
    return app


@pytest.fixture
def http(monkeypatch):
    monkeypatch.delenv("TRADING_API_KEY", raising=False)
    return TestClient(_app())


def test_route_is_registered_on_the_real_app():
    paths = {getattr(r, "path", None) for r in routes.app.routes}
    assert "/api/schwab/reload-token" in paths


def test_reload_endpoint_reloads_and_verifies(monkeypatch, http):
    monitor = _Monitor()
    monkeypatch.setattr(routes, "trading_engine", _engine(monitor), raising=False)
    body = http.post("/api/schwab/reload-token").json()
    assert body["success"] is True
    assert body["error"] is None
    assert body["data"]["reloaded"] is True
    assert body["data"]["verified"] is True
    assert body["data"]["auth"]["schwab_auth_ok"] is True
    assert monitor.reload_calls == [True]


def test_reload_endpoint_reports_nothing_newer(monkeypatch, http):
    monitor = _Monitor(reload=ReloadResult(False, "not_newer"))
    monkeypatch.setattr(routes, "trading_engine", _engine(monitor), raising=False)
    body = http.post("/api/schwab/reload-token").json()
    assert body["success"] is True
    assert body["data"]["reloaded"] is False
    assert body["data"]["reason"] == "not_newer"
    assert body["data"]["verified"] is True


def test_reload_endpoint_reports_failed_verification(monkeypatch, http):
    monitor = _Monitor()
    engine = _engine(monitor, client=_Client(status_code=401))
    monkeypatch.setattr(routes, "trading_engine", engine, raising=False)
    body = http.post("/api/schwab/reload-token").json()
    assert body["success"] is False
    assert body["data"]["verified"] is False
    assert "401" in body["error"]


def test_reload_endpoint_without_engine_or_monitor(monkeypatch, http):
    monkeypatch.setattr(routes, "trading_engine", None, raising=False)
    body = http.post("/api/schwab/reload-token").json()
    assert body["success"] is False and body["data"] is None and body["error"]

    monkeypatch.setattr(routes, "trading_engine", _engine(None), raising=False)
    body = http.post("/api/schwab/reload-token").json()
    assert body["success"] is False and body["error"]


def test_reload_endpoint_requires_bearer_when_key_set(monkeypatch):
    monkeypatch.setenv("TRADING_API_KEY", "sentinel-key")
    monitor = _Monitor()
    monkeypatch.setattr(routes, "trading_engine", _engine(monitor), raising=False)
    client = TestClient(_app())
    assert client.post("/api/schwab/reload-token").status_code == 401
    assert monitor.reload_calls == []
    ok = client.post("/api/schwab/reload-token",
                     headers={"Authorization": "Bearer sentinel-key"})
    assert ok.status_code == 200 and ok.json()["success"] is True


def test_reload_endpoint_says_restart_required_when_started_disconnected(monkeypatch, http):
    engine = _engine(_Monitor(), account_hash=None)
    monkeypatch.setattr(routes, "trading_engine", engine, raising=False)
    body = http.post("/api/schwab/reload-token").json()
    assert body["success"] is False
    assert body["data"]["verified"] is True
    assert body["data"]["restart_required"] is True
    assert "restart" in body["error"]


def test_reload_endpoint_is_rate_limited(monkeypatch):
    monitor = _Monitor()
    monkeypatch.delenv("TRADING_API_KEY", raising=False)
    monkeypatch.setattr(routes, "trading_engine", _engine(monitor), raising=False)
    client = TestClient(_app(min_interval=60.0))
    assert client.post("/api/schwab/reload-token").json()["success"] is True
    second = client.post("/api/schwab/reload-token").json()
    assert second["success"] is False and "too many" in second["error"]
    assert monitor.reload_calls == [True]
