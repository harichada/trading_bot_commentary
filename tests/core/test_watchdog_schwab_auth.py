"""Watchdog: a dead Schwab token is an operator alert, never a restart.

v-schwab-auth-monitor-2026-12-07. A restart cannot fix an expired token
and would only burn the daily restart budget.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class _Stub(BaseHTTPRequestHandler):
    payload: dict = {}

    def do_GET(self):  # noqa: N802
        body = json.dumps(self.payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_POST = do_GET

    def log_message(self, *_args):
        return


def _watchdog(payload: dict, tmp_path) -> subprocess.CompletedProcess:
    handler = type("_H", (_Stub,), {"payload": payload})
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        env = dict(os.environ)
        env.update({
            "TRADING_API_KEY": "sentinel",
            "TRADING_BOT_PORT": str(srv.server_address[1]),
            "WATCHDOG_HOST": "127.0.0.1", "WATCHDOG_CURL_TIMEOUT": "2",
            "WATCHDOG_REQUIRE_LIVE": "1",
            "WATCHDOG_LOG": str(tmp_path / "wd.log"),
            "WATCHDOG_STATE": str(tmp_path / "wd.state"),
            "WATCHDOG_LOCK": str(tmp_path / "wd.lock"),
            "WATCHDOG_LASTRUN": str(tmp_path / "wd.lastrun"),
        })
        return subprocess.run(["bash", "scripts/bot_watchdog.sh", "--dry-run"],
                              capture_output=True, text=True, timeout=60, env=env)
    finally:
        srv.shutdown()
        srv.server_close()


_DEAD = {"schwab_connected": False, "schwab_auth_ok": False,
         "schwab_auth_failed": True, "schwab_auth_error": "invalid_grant",
         "schwab_auth_failed_since": "2026-12-07T07:20:24"}


def test_dead_token_alerts_operator_without_restart(tmp_path):
    done = _watchdog({"bot_running": True, "mode": "live", **_DEAD}, tmp_path)
    out = done.stdout + done.stderr
    assert done.returncode == 0
    assert "OPERATOR ACTION REQUIRED" in out
    assert "reauth_schwab.py" in out
    assert "2026-12-07T07:20:24" in out
    assert "would restart" not in out and "health FAILED" not in out
    assert "health ok" not in out


def test_dead_token_does_not_mask_a_stopped_engine(tmp_path):
    done = _watchdog({"bot_running": False, "mode": "live", **_DEAD}, tmp_path)
    out = done.stdout + done.stderr
    assert "reason=bot_not_running" in out and done.returncode == 1


def test_healthy_auth_fields_are_plain_ok(tmp_path):
    done = _watchdog({"bot_running": True, "mode": "live", "schwab_connected": True,
                      "schwab_auth_ok": True, "schwab_auth_failed": False}, tmp_path)
    out = done.stdout + done.stderr
    assert done.returncode == 0 and "health ok" in out
    assert "OPERATOR ACTION REQUIRED" not in out


def test_status_without_auth_fields_is_still_ok(tmp_path):
    """An older bot build (no schwab_auth_* fields) must keep passing."""
    done = _watchdog({"bot_running": True, "mode": "live"}, tmp_path)
    assert done.returncode == 0 and "health ok" in (done.stdout + done.stderr)
