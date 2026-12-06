"""Event-time replay of a single session of linear positions and USD marks."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class OpeningPosition:
    quantity: int
    mark_cents: int


@dataclass(frozen=True)
class PriceEvent:
    event_id: str
    minute: int
    symbol: str
    mark_cents: int


@dataclass(frozen=True)
class TradeEvent:
    event_id: str
    minute: int
    symbol: str
    quantity_delta: int
    fill_cents: int


Event = PriceEvent | TradeEvent
Update = Literal["on_time", "late", "duplicate"]


@dataclass(frozen=True)
class RiskSnapshot:
    minute: int
    pnl_cents: int
    # One basis point of a cent equals one millionth of a dollar.
    stress_microusd: tuple[int, ...]


@dataclass
class _Book:
    quantities: dict[str, int]
    marks: dict[str, int]
    cash_cents: int
    risk: RiskSnapshot


class RiskReplay:
    """Apply events in arrival order and materialize event-time minute closes.

    Minute zero is the opening book. Events at the same minute are ordered by
    event ID. Marks carry forward until superseded. Each new event rebuilds
    from the preceding minute's checkpoint through the latest observed minute.
    """

    def __init__(
        self,
        opening: Mapping[str, OpeningPosition],
        scenarios_bps: Mapping[str, Mapping[str, int]],
        close_minute: int,
    ):
        if type(close_minute) is not int or close_minute < 1:
            raise ValueError("Close minute must be a positive integer.")
        if not opening or any(
            type(position.quantity) is not int
            or type(position.mark_cents) is not int
            or position.mark_cents <= 0
            for position in opening.values()
        ):
            raise ValueError("Opening positions require integer shares and positive cent marks.")
        for shocks in scenarios_bps.values():
            if shocks.keys() - opening.keys() or any(
                type(shock) is not int or shock < -10_000 for shock in shocks.values()
            ):
                raise ValueError("Shocks require known symbols and integer basis points of at least -10000.")

        self._close_minute = close_minute
        self._scenarios = tuple(dict(shocks) for shocks in scenarios_bps.values())
        quantities = {symbol: position.quantity for symbol, position in opening.items()}
        marks = {symbol: position.mark_cents for symbol, position in opening.items()}
        self._opening_value = sum(quantities[symbol] * mark for symbol, mark in marks.items())
        self._seen: dict[str, Event] = {}
        self._events: dict[int, list[Event]] = defaultdict(list)
        morning_risk = self._value(0, quantities, marks, 0)
        self._timeline = [_Book(quantities, marks, 0, morning_risk)]

    @property
    def snapshots(self) -> tuple[RiskSnapshot, ...]:
        return tuple(book.risk for book in self._timeline)

    def ingest(self, event: Event) -> Update:
        if not isinstance(event, (PriceEvent, TradeEvent)):
            raise TypeError("Expected a price or trade event.")
        if not isinstance(event.event_id, str) or not event.event_id:
            raise ValueError("Event ID must be a nonempty string.")
        if type(event.minute) is not int or not 1 <= event.minute <= self._close_minute:
            raise ValueError("Event minute is outside the session.")
        if event.symbol not in self._timeline[0].marks:
            raise ValueError(f"Unknown symbol: {event.symbol}")
        cents = event.mark_cents if isinstance(event, PriceEvent) else event.fill_cents
        if type(cents) is not int or cents <= 0:
            raise ValueError("Event price must be a positive integer in cents.")
        if isinstance(event, TradeEvent) and (type(event.quantity_delta) is not int or not event.quantity_delta):
            raise ValueError("Trade requires a nonzero integer share delta.")

        if event.event_id in self._seen:
            if event != self._seen[event.event_id]:
                raise ValueError(f"Conflicting payload for event ID {event.event_id!r}.")
            return "duplicate"

        latest_minute = self._timeline[-1].risk.minute
        self._seen[event.event_id] = event
        self._events[event.minute].append(event)
        start = min(event.minute, latest_minute + 1)
        previous = self._timeline[start - 1]
        revised = []
        for minute in range(start, max(latest_minute, event.minute) + 1):
            previous = self._advance(previous, minute)
            revised.append(previous)
        self._timeline[start:] = revised
        return "late" if event.minute < latest_minute else "on_time"

    def _advance(self, previous: _Book, minute: int) -> _Book:
        quantities = previous.quantities.copy()
        marks = previous.marks.copy()
        cash = previous.cash_cents
        for event in sorted(self._events.get(minute, ()), key=lambda event: event.event_id):
            if isinstance(event, PriceEvent):
                marks[event.symbol] = event.mark_cents
            else:
                quantities[event.symbol] += event.quantity_delta
                cash -= event.quantity_delta * event.fill_cents
        return _Book(quantities, marks, cash, self._value(minute, quantities, marks, cash))

    def _value(
        self,
        minute: int,
        quantities: dict[str, int],
        marks: dict[str, int],
        cash: int,
    ) -> RiskSnapshot:
        notionals = {symbol: quantity * marks[symbol] for symbol, quantity in quantities.items()}
        stress = tuple(
            sum(notional * shocks.get(symbol, 0) for symbol, notional in notionals.items())
            for shocks in self._scenarios
        )
        return RiskSnapshot(minute, cash + sum(notionals.values()) - self._opening_value, stress)
