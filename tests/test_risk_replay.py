from decimal import Decimal
from subprocess import run
import sys

import pytest

from common.risk_replay import OpeningPosition, PriceEvent, RiskReplay, RiskSnapshot, TradeEvent
from scripts import replay_risk


def test_late_mark_restates_history_without_overwriting_a_newer_mark():
    opening = {"LONG": OpeningPosition(10, 10_000), "SHORT": OpeningPosition(-4, 5_000)}
    scenarios = {"Sell-off": {"LONG": -1_000, "SHORT": -1_000}}
    book = RiskReplay(opening, scenarios, close_minute=3)
    fill = TradeEvent("trade", 1, "LONG", 2, 10_500)
    late = PriceEvent("first-mark", 1, "LONG", 11_000)
    close = PriceEvent("close-mark", 3, "LONG", 12_000)

    assert book.ingest(fill) == "on_time"
    assert book.ingest(close) == "on_time"
    before = book.snapshots
    assert book.ingest(fill) == "duplicate"
    assert book.snapshots == before
    assert book.ingest(late) == "late"
    assert book.snapshots == (
        RiskSnapshot(0, 0, (-80_000_000,)),
        RiskSnapshot(1, 11_000, (-112_000_000,)),
        RiskSnapshot(2, 11_000, (-112_000_000,)),
        RiskSnapshot(3, 23_000, (-124_000_000,)),
    )
    assert book.snapshots[-1] == before[-1]

    fresh = RiskReplay(opening, scenarios, close_minute=3)
    for event in (late, fill, close):
        fresh.ingest(event)
    assert fresh.snapshots == book.snapshots


def test_same_minute_marks_use_stable_order_and_conflicting_ids_leave_history_intact():
    book = RiskReplay({"A": OpeningPosition(1, 100)}, {}, close_minute=1)
    assert book.ingest(PriceEvent("quote-02", 1, "A", 125)) == "on_time"
    assert book.ingest(PriceEvent("quote-01", 1, "A", 105)) == "on_time"
    before = book.snapshots
    assert before[-1].pnl_cents == 25
    with pytest.raises(ValueError, match="Conflicting payload"):
        book.ingest(PriceEvent("quote-02", 1, "A", 110))
    assert book.snapshots == before


def test_documented_demo_command_checks_reconciliation_and_reports_latency():
    result = run([sys.executable, "-m", "scripts.replay_risk"], capture_output=True, text=True, check=True)
    assert "Result: PASS (391 snapshots checked)" in result.stdout
    assert "minute history unchanged" in result.stdout
    assert "p95 update latency:" in result.stdout
    assert "Late update latency:" in result.stdout


def test_demo_fails_when_batch_disagrees(monkeypatch, capsys):
    reference = replay_risk.batch_reference

    def wrong_close(source, as_of):
        pnl, *stress = reference(source, as_of)
        if as_of == replay_risk.CLOSE_MINUTE:
            pnl += Decimal("0.01")
        return pnl, *stress

    monkeypatch.setattr(replay_risk, "batch_reference", wrong_close)
    assert replay_risk.main() == 1
    assert "Result: FAIL" in capsys.readouterr().out
