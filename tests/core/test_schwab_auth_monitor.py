"""Tests for core.schwab_auth_monitor (v-schwab-auth-monitor-2026-12-07).

A real schwab-py client is built offline from a fake token file, so these
tests also pin the schwab-py / authlib attributes the reload relies on
(`client.session.token`, `client.token_metadata`, `session.update_token`,
the `refresh_token_response` hook): a library upgrade that changes them
fails here rather than in production.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from urllib.parse import urlencode

import pytest
from schwab import auth

from core.schwab_auth_monitor import SchwabAuthMonitor

OLD_TS = 1_796_000_000
NEW_TS = OLD_TS + 7 * 86400


def _token(tag: str) -> dict:
    return {
        "access_token": f"ACCESS-{tag}-SECRET",
        "refresh_token": f"REFRESH-{tag}-SECRET",
        "token_type": "Bearer",
        "expires_in": 1800,
        "expires_at": 4_000_000_000,
        "scope": "api",
    }


def _write(path: Path, tag: str, ts: int) -> None:
    path.write_text(json.dumps({"creation_timestamp": ts, "token": _token(tag)}))


class _Clock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class _Req:
    def __init__(self, refresh_token: str) -> None:
        self.content = urlencode(
            {"grant_type": "refresh_token", "refresh_token": refresh_token}
        ).encode()


class _Resp:
    def __init__(self, status: int, body, refresh_token: str = "REFRESH-old-SECRET") -> None:
        self.status_code = status
        self._body = body
        self.request = _Req(refresh_token)

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


_INVALID = {
    "error": "unsupported_token_type",
    "error_description": '{"error_description":"Refresh token is invalid, '
                         'expired or revoked","error":"invalid_grant"}',
}


@pytest.fixture
def setup(tmp_path):
    path = tmp_path / "token.json"
    _write(path, "old", OLD_TS)
    client = auth.client_from_token_file(str(path), "key", "secret")
    clock = _Clock()
    monitor = SchwabAuthMonitor(client, path, clock=clock)
    monitor.install()
    return client, path, monitor, clock


def _hook(client, resp):
    """Run the response through every registered refresh hook, like authlib."""
    for hook in client.session.compliance_hook["refresh_token_response"]:
        resp = hook(resp)
    return resp


def test_healthy_by_default(setup):
    _, _, monitor, _ = setup
    snap = monitor.snapshot()
    assert snap["auth_ok"] is True
    assert snap["auth_failed"] is False
    assert snap["auth_error"] is None
    assert snap["failed_since"] is None
    assert snap["loaded_creation_ts"] == OLD_TS


def test_install_registers_hook(setup):
    client, _, _, _ = setup
    assert len(client.session.compliance_hook["refresh_token_response"]) == 1


def test_invalid_grant_marks_failure_and_returns_response(setup):
    client, _, monitor, _ = setup
    resp = _Resp(400, _INVALID)
    assert _hook(client, resp) is resp
    snap = monitor.snapshot()
    assert snap["auth_ok"] is False
    assert snap["auth_failed"] is True
    assert snap["auth_error"] == "invalid_grant"
    assert snap["failed_since"] is not None
    assert snap["failure_count"] == 1


def test_failure_count_grows_and_since_is_kept(setup):
    client, _, monitor, clock = setup
    _hook(client, _Resp(400, _INVALID))
    since = monitor.snapshot()["failed_since"]
    clock.now += 5
    _hook(client, _Resp(401, {"error": "invalid_client"}))
    snap = monitor.snapshot()
    assert snap["failure_count"] == 2
    assert snap["failed_since"] == since
    assert snap["auth_error"] == "invalid_client"


def test_success_clears_failure(setup):
    client, _, monitor, _ = setup
    _hook(client, _Resp(400, _INVALID))
    _hook(client, _Resp(200, _token("old2")))
    snap = monitor.snapshot()
    assert snap["auth_ok"] is True
    assert snap["failure_count"] == 0
    assert snap["failed_since"] is None


def test_server_error_is_not_an_auth_failure(setup):
    client, _, monitor, _ = setup
    _hook(client, _Resp(503, ValueError("not json")))
    _hook(client, _Resp(429, {"error": "slow_down"}))
    assert monitor.snapshot()["auth_ok"] is True


def test_hook_never_raises_on_garbage(setup):
    client, _, monitor, _ = setup
    resp = _Resp(400, ValueError("not json"))
    assert _hook(client, resp) is resp
    assert _hook(client, object()) is not None
    assert monitor.snapshot()["auth_failed"] is True  # the 400 still counts


def test_reload_updates_session_and_metadata(setup):
    client, path, monitor, _ = setup
    _write(path, "new", NEW_TS)
    result = monitor.reload_from_file(force=True)
    assert result.reloaded is True
    assert client.session.token["refresh_token"] == "REFRESH-new-SECRET"
    assert client.session.token["access_token"] == "ACCESS-new-SECRET"
    assert client.token_metadata.token["access_token"] == "ACCESS-new-SECRET"
    assert client.token_metadata.creation_timestamp == NEW_TS
    snap = monitor.snapshot()
    assert snap["loaded_creation_ts"] == NEW_TS
    assert snap["last_reload_at"] is not None


def test_write_after_reload_keeps_new_creation_timestamp(setup):
    client, path, monitor, _ = setup
    _write(path, "new", NEW_TS)
    monitor.reload_from_file(force=True)
    client.session.update_token(_token("new2"))
    on_disk = json.loads(path.read_text())
    assert on_disk["creation_timestamp"] == NEW_TS
    assert on_disk["token"]["refresh_token"] == "REFRESH-new2-SECRET"


@pytest.mark.parametrize("content", [
    "{not json",
    json.dumps({"token": _token("x")}),
    json.dumps({"creation_timestamp": NEW_TS}),
    json.dumps({"creation_timestamp": "soon", "token": _token("x")}),
    json.dumps({"creation_timestamp": NEW_TS, "token": {"access_token": "a"}}),
    json.dumps({"creation_timestamp": OLD_TS, "token": _token("x")}),
    json.dumps({"creation_timestamp": OLD_TS - 1, "token": _token("x")}),
])
def test_bad_or_not_newer_file_is_not_loaded(setup, content):
    client, path, monitor, _ = setup
    path.write_text(content)
    result = monitor.reload_from_file(force=True)
    assert result.reloaded is False
    assert result.reason
    assert client.session.token["refresh_token"] == "REFRESH-old-SECRET"
    assert client.token_metadata.creation_timestamp == OLD_TS


def test_missing_file_is_not_loaded(setup):
    _, path, monitor, _ = setup
    path.unlink()
    result = monitor.reload_from_file(force=True)
    assert result.reloaded is False and result.reason == "unreadable"


def test_failure_with_newer_file_recovers_without_alerting(setup, caplog):
    client, path, monitor, _ = setup
    _write(path, "new", NEW_TS)
    caplog.set_level(logging.INFO)
    _hook(client, _Resp(400, _INVALID))
    assert "OPERATOR ACTION REQUIRED" not in caplog.text
    assert monitor.snapshot()["failure_count"] == 0


def test_failure_without_newer_file_alerts_once(setup, caplog):
    client, _, _, _ = setup
    caplog.set_level(logging.INFO)
    _hook(client, _Resp(400, _INVALID))
    _hook(client, _Resp(400, _INVALID))
    assert caplog.text.count("OPERATOR ACTION REQUIRED") == 1


def test_failure_triggers_reload_of_newer_file_and_clears(setup):
    client, path, monitor, _ = setup
    _write(path, "new", NEW_TS)
    _hook(client, _Resp(400, _INVALID))
    assert client.session.token["refresh_token"] == "REFRESH-new-SECRET"
    snap = monitor.snapshot()
    assert snap["auth_ok"] is True
    assert snap["loaded_creation_ts"] == NEW_TS


def test_reload_attempts_are_throttled(setup):
    client, path, monitor, clock = setup
    _hook(client, _Resp(400, _INVALID))          # attempt 1: nothing newer
    _write(path, "new", NEW_TS)
    clock.now += 5
    _hook(client, _Resp(400, _INVALID))          # inside the 15 s window
    assert client.session.token["refresh_token"] == "REFRESH-old-SECRET"
    clock.now += 11
    _hook(client, _Resp(400, _INVALID))          # window passed
    assert client.session.token["refresh_token"] == "REFRESH-new-SECRET"


def test_stale_inflight_failure_is_ignored_after_reload(setup):
    client, path, monitor, _ = setup
    _write(path, "new", NEW_TS)
    monitor.reload_from_file(force=True)
    # A refresh started with the OLD refresh token answers after the reload.
    _hook(client, _Resp(400, _INVALID, refresh_token="REFRESH-old-SECRET"))
    assert monitor.snapshot()["auth_ok"] is True
    # ...but a failure of the token now loaded does count.
    _hook(client, _Resp(400, _INVALID, refresh_token="REFRESH-new-SECRET"))
    assert monitor.snapshot()["auth_ok"] is False


def test_guarded_write_skips_when_disk_is_newer_and_reloads(setup):
    client, path, monitor, _ = setup
    _write(path, "new", NEW_TS)
    # The old token refreshed successfully in memory; writing it would
    # clobber the re-issued token on disk.
    client.session.update_token(_token("old-refreshed"))
    on_disk = json.loads(path.read_text())
    assert on_disk["creation_timestamp"] == NEW_TS
    assert on_disk["token"]["refresh_token"] == "REFRESH-new-SECRET"
    assert client.session.token["refresh_token"] == "REFRESH-new-SECRET"
    assert client.token_metadata.creation_timestamp == NEW_TS


def test_guarded_write_passes_through_normally(setup):
    client, path, _, _ = setup
    client.session.update_token(_token("old-refreshed"))
    on_disk = json.loads(path.read_text())
    assert on_disk["creation_timestamp"] == OLD_TS
    assert on_disk["token"]["refresh_token"] == "REFRESH-old-refreshed-SECRET"


def test_token_expiry_is_seven_days_after_creation(setup):
    _, _, monitor, _ = setup
    from datetime import datetime, timedelta
    expected = datetime.fromtimestamp(OLD_TS) + timedelta(days=7)
    assert monitor.snapshot()["token_expires_at"] == expected.isoformat(timespec="seconds")


def test_no_token_material_in_logs(setup, caplog):
    client, path, monitor, _ = setup
    caplog.set_level(logging.DEBUG)
    _hook(client, _Resp(400, _INVALID))
    _write(path, "new", NEW_TS)
    monitor.reload_from_file(force=True)
    client.session.update_token(_token("new2"))
    path.write_text("{broken")
    monitor.reload_from_file(force=True)
    _hook(client, _Resp(400, _INVALID, refresh_token="REFRESH-new2-SECRET"))
    assert "SECRET" not in caplog.text
    assert "SECRET" not in json.dumps(monitor.snapshot())


def test_reload_reports_error_when_client_lacks_attributes(tmp_path):
    path = tmp_path / "token.json"
    _write(path, "new", NEW_TS)

    class _Bare:
        pass

    monitor = SchwabAuthMonitor(_Bare(), path)
    monitor.install()  # must not raise
    result = monitor.reload_from_file(force=True)
    assert result.reloaded is False
    assert result.reason == "client_unsupported"
