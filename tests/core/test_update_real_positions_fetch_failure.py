"""A failed Schwab positions fetch must not be read as "no positions".

v-schwab-auth-monitor-2026-12-07: `_update_real_positions` used
`get_schwab_positions()`, which returns [] both for "the account is flat"
and for "the call failed". On a failed call the removal sweep then closed
every tracked position as `external_close`, wrote invented P&L into
`trade_history` and moved `risk_manager.consecutive_losses`.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

from core.engine import TradingEngineWithCommentary as Engine
from core.models import TradingMode


def _position(symbol: str = "AAPL") -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol, side="long", quantity=10, entry_price=100.0,
        current_price=90.0, entry_time=datetime(2026, 12, 7, 9, 31),
        reasoning="test", mode="live",
    )


class _Response:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict:
        return self._payload


class _Client:
    class Account:
        class Fields:
            POSITIONS = "positions"

    def __init__(self, outcome) -> None:
        self._outcome = outcome

    def get_account(self, *_args, **_kwargs):
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


class _Eng:
    _update_real_positions = Engine._update_real_positions
    _fetch_schwab_positions = Engine._fetch_schwab_positions
    get_schwab_positions = Engine.get_schwab_positions

    def __init__(self, outcome) -> None:
        self.mode = TradingMode.LIVE
        self.schwab_client = _Client(outcome)
        self.account_id = "acct"
        self.account_hash = "hash"
        self.positions = {"AAPL": _position()}
        self.trade_history = []
        self.commentary = MagicMock()
        self.data_provider = None
        self.risk_manager = SimpleNamespace(consecutive_losses=0, last_loss_date=None)

    async def _update_and_track_real_positions(self) -> None:
        return None


def _sweep(outcome) -> _Eng:
    eng = _Eng(outcome)
    asyncio.run(eng._update_real_positions())
    return eng


def _assert_untouched(eng: _Eng) -> None:
    assert list(eng.positions) == ["AAPL"]
    assert eng.trade_history == []
    assert eng.risk_manager.consecutive_losses == 0


def test_fetch_exception_keeps_tracked_positions():
    _assert_untouched(_sweep(RuntimeError("invalid_grant")))


def test_non_200_keeps_tracked_positions():
    _assert_untouched(_sweep(_Response(401)))


def test_fetch_returns_none_on_failure_and_list_on_success():
    assert asyncio.run(_Eng(RuntimeError("boom"))._fetch_schwab_positions()) is None
    assert asyncio.run(_Eng(_Response(500))._fetch_schwab_positions()) is None
    flat = _Response(200, {"securitiesAccount": {"positions": []}})
    assert asyncio.run(_Eng(flat)._fetch_schwab_positions()) == []


def test_get_schwab_positions_still_returns_list_on_failure():
    assert asyncio.run(_Eng(RuntimeError("boom")).get_schwab_positions()) == []
    assert asyncio.run(_Eng(_Response(401)).get_schwab_positions()) == []


def test_no_client_or_account_is_unknown_not_flat():
    eng = _Eng(_Response(200))
    eng.account_id = None
    assert asyncio.run(eng._fetch_schwab_positions()) is None
    assert asyncio.run(eng.get_schwab_positions()) == []


def test_successful_empty_response_still_removes_position():
    eng = _sweep(_Response(200, {"securitiesAccount": {"positions": []}}))
    assert eng.positions == {}
    assert [t["exit_reason"] for t in eng.trade_history] == ["external_close"]
    assert eng.risk_manager.consecutive_losses == 1


def test_position_still_at_broker_is_kept():
    held = _Response(200, {"securitiesAccount": {"positions": [{
        "instrument": {"symbol": "AAPL", "assetType": "EQUITY"},
        "longQuantity": 10, "shortQuantity": 0,
        "averagePrice": 100.0, "marketValue": 900.0,
    }]}})
    _assert_untouched(_sweep(held))


# ── startup recovery of EXITING positions ────────────────────────────

def _recover(outcome) -> SimpleNamespace:
    from core.position_state import PositionState

    pos = SimpleNamespace(
        symbol="AAPL", state=PositionState.EXITING.value, mode="live",
        exiting_started_at=None, state_reason=None, zombie_reason=None,
        state_changed_at=None,
    )
    eng = _Eng(outcome)
    eng.positions = {"AAPL": pos}
    eng.simulated_positions = {}
    eng._ensure_position_lock = lambda _pos: None
    eng._audit = lambda *a, **k: None
    asyncio.run(Engine._recover_inflight_exits(eng))
    return pos


def test_recovery_does_not_confirm_a_close_on_failed_fetch():
    from core.position_state import PositionState

    for outcome in (RuntimeError("invalid_grant"), _Response(401)):
        pos = _recover(outcome)
        assert pos.state == PositionState.ZOMBIE.value
        assert "recovery_failed" in pos.zombie_reason


def test_recovery_confirms_close_when_broker_answers_flat():
    from core.position_state import PositionState

    pos = _recover(_Response(200, {"securitiesAccount": {"positions": []}}))
    assert pos.state == PositionState.CLOSED.value
