"""Run with python3 -m scripts.replay_risk from the repository root."""

from collections import Counter
from decimal import Decimal
from math import ceil
from time import perf_counter_ns

from common.risk_replay import Event, OpeningPosition, PriceEvent, RiskReplay, RiskSnapshot, TradeEvent


CLOSE_MINUTE = 390
OPENING = {
    "SYN_TECH": OpeningPosition(160, 15_000),
    "SYN_BANK": OpeningPosition(-90, 8_250),
    "SYN_ENERGY": OpeningPosition(210, 6_200),
    "SYN_INDEX": OpeningPosition(25, 47_500),
}
SCENARIOS_BPS = {
    "Broad sell-off": dict.fromkeys(OPENING, -1_000),
    "Sector rotation": {
        "SYN_TECH": -1_500,
        "SYN_BANK": 400,
        "SYN_ENERGY": 1_200,
        "SYN_INDEX": -300,
    },
}
LATE_MINUTE = 387
LATE_ID = f"price-{LATE_MINUTE:03d}-SYN_ENERGY"
DUPLICATE_ID = "trade-114-SYN_BANK"
METRICS = ("Intraday P&L", *SCENARIOS_BPS)


def synthetic_day() -> tuple[Event, ...]:
    """Generate the complete source ledger before introducing delivery faults."""
    prices = []
    for minute in range(1, CLOSE_MINUTE + 1):
        for index, (symbol, position) in enumerate(OPENING.items(), start=1):
            # Energy's final mark precedes the close. Other symbols quote through 16:00.
            if symbol == "SYN_ENERGY" and minute > LATE_MINUTE:
                continue
            change = ((minute * (index + 7)) % 91 - 45) + minute * (3 - index) // 2
            prices.append(PriceEvent(f"price-{minute:03d}-{symbol}", minute, symbol, position.mark_cents + change))
    trades = [
        TradeEvent("trade-030-SYN_TECH", 30, "SYN_TECH", 45, 15_045),
        TradeEvent(DUPLICATE_ID, 114, "SYN_BANK", -35, 8_302),
        TradeEvent("trade-114-SYN_INDEX", 114, "SYN_INDEX", -5, 47_450),
        TradeEvent("trade-237-SYN_ENERGY", 237, "SYN_ENERGY", -70, 6_195),
        TradeEvent("trade-352-SYN_TECH", 352, "SYN_TECH", -25, 15_401),
    ]
    return tuple(sorted([*prices, *trades], key=lambda event: (event.minute, event.event_id)))


def batch_reference(source: tuple[Event, ...], as_of: int) -> tuple[Decimal, ...]:
    """Value the source ledger through a cutoff without the replay state or reducer."""
    pnl = Decimal(0)
    unshocked_value = Decimal(0)
    shocked_values = dict.fromkeys(SCENARIOS_BPS, Decimal(0))
    for symbol, opening in OPENING.items():
        latest = max(
            (event for event in source
             if isinstance(event, PriceEvent) and event.symbol == symbol and event.minute <= as_of),
            key=lambda event: (event.minute, event.event_id),
            default=None,
        )
        mark = Decimal(latest.mark_cents if latest else opening.mark_cents) / 100
        pnl += opening.quantity * (mark - Decimal(opening.mark_cents) / 100)
        shares = opening.quantity
        for event in source:
            if isinstance(event, TradeEvent) and event.symbol == symbol and event.minute <= as_of:
                pnl += event.quantity_delta * (mark - Decimal(event.fill_cents) / 100)
                shares += event.quantity_delta
        unshocked_value += shares * mark
        for name, shocks in SCENARIOS_BPS.items():
            shocked_mark = mark * (1 + Decimal(shocks.get(symbol, 0)) / 10_000)
            shocked_values[name] += shares * shocked_mark
    return pnl, *(value - unshocked_value for value in shocked_values.values())


def usd(snapshot: RiskSnapshot) -> tuple[Decimal, ...]:
    return Decimal(snapshot.pnl_cents) / 100, *(Decimal(value) / 1_000_000 for value in snapshot.stress_microusd)


def session_time(minute: int) -> str:
    hour, minute = divmod(9 * 60 + 30 + minute, 60)
    return f"{hour:02d}:{minute:02d}"


def main() -> int:
    source = synthetic_day()
    late_quote = next(event for event in source if event.event_id == LATE_ID)
    duplicate_trade = next(event for event in source if event.event_id == DUPLICATE_ID)
    replay = RiskReplay(OPENING, SCENARIOS_BPS, CLOSE_MINUTE)
    counts: Counter[str] = Counter()
    update_ns = []
    for event in source:
        if event == late_quote:
            continue
        started = perf_counter_ns()
        outcome = replay.ingest(event)
        update_ns.append(perf_counter_ns() - started)
        counts[outcome] += 1

    before_faults = replay.snapshots
    counts[replay.ingest(duplicate_trade)] += 1
    unchanged_by_duplicate = before_faults == replay.snapshots
    started = perf_counter_ns()
    outcome = replay.ingest(late_quote)
    late_ns = perf_counter_ns() - started
    counts[outcome] += 1
    update_ns.append(late_ns)
    finalized = replay.snapshots

    # The batch calculation reads the clean ledger, including the withheld quote.
    references = [batch_reference(source, minute) for minute in range(CLOSE_MINUTE + 1)]
    errors = [
        tuple(abs(actual - expected) for actual, expected in zip(usd(snapshot), reference, strict=True))
        for snapshot, reference in zip(finalized, references, strict=True)
    ]
    max_errors = tuple(map(max, zip(*errors)))
    p95_ns = sorted(update_ns)[ceil(0.95 * len(update_ns)) - 1]

    print("Portfolio Pulse risk replay | Synthetic U.S. equity session, 09:30–16:00 ET")
    print(f"{len(OPENING)} instruments | {len(source)} unique events | {len(finalized)} minute snapshots")
    print(f"Events applied: {counts['on_time']} on time, {counts['late']} late. Duplicates: {counts['duplicate']}.")
    duplicate_result = "unchanged" if unchanged_by_duplicate else "changed"
    print(f"Duplicate {duplicate_trade.event_id} after 16:00: minute history {duplicate_result}.")
    print(f"Late {late_quote.symbol} quote as of {session_time(late_quote.minute)}, delivered after 16:00.")
    print("\nSnapshots in USD. Stress is incremental P&L from each price shock.")
    print(f"{'Event time':<12} {'Delivery state':<15}" + "".join(f"{name:>18}" for name in METRICS))
    for minute, label, snapshot in (
        (150, "Finalized", finalized[150]),
        (LATE_MINUTE, "Before late", before_faults[LATE_MINUTE]),
        (LATE_MINUTE, "Finalized", finalized[LATE_MINUTE]),
        (CLOSE_MINUTE, "Before late", before_faults[-1]),
        (CLOSE_MINUTE, "Finalized", finalized[-1]),
    ):
        print(f"{session_time(minute):<12} {label:<15}" + "".join(f"{value:>18,.6f}" for value in usd(snapshot)))

    print("\nIndependent batch reconciliation (USD)")
    print(f"{'Metric':<17} {'Batch at close':>16} {'Close abs error':>16} {'Max abs error':>16}")
    for name, batch, close_error, max_error in zip(METRICS, references[-1], errors[-1], max_errors, strict=True):
        print(f"{name:<17} {batch:>16,.6f} {close_error:>16.6f} {max_error:>16.6f}")
    print(f"p95 update latency: {p95_ns / 1_000:.2f} us ({len(update_ns)} applied events, in-process)")
    print(f"Late update latency: {late_ns / 1_000:.2f} us ({CLOSE_MINUTE - LATE_MINUTE + 1} minutes rebuilt)")

    passed = (
        counts == {"on_time": len(source) - 1, "late": 1, "duplicate": 1}
        and unchanged_by_duplicate
        and finalized[LATE_MINUTE] != before_faults[LATE_MINUTE]
        and finalized[-1] != before_faults[-1]
        and all(error == 0 for error in max_errors)
    )
    print(f"Result: {'PASS' if passed else 'FAIL'} ({len(errors)} snapshots checked)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
