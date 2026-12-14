"""Reconcile one USD clearing account and business date from desk and broker records."""

from dataclasses import asdict, dataclass
from decimal import Context, Decimal, DecimalException, Inexact, localcontext

import pandas as pd

from common.risk_replay import OpeningPosition, PriceEvent, RiskReplay, TradeEvent

ZERO = Decimal(0)
# Trap precision loss in cash arithmetic. Utilization is a display ratio.
CASH_CONTEXT = Context(prec=64)
CASH_CONTEXT.traps[Inexact] = True
KEYS = ("contract", "tenor", "exchange")
INTERNAL_REQUIRED = (*KEYS, "lots", "contract_multiplier", "avg_entry_price",
                     "settle_price", "initial_margin_per_lot")
BROKER_REQUIRED = (*KEYS, "lots", "settle_price", "variation_margin", "fees")
REPORT_COLUMNS = [
    *KEYS, "status", "breaks", "internal_lots", "broker_lots",
    "previous_settle_price", "opening_lots", "trade_cost", "internal_settle_price", "broker_settle_price",
    "internal_variation_margin", "broker_variation_margin", "variation_margin_variance",
    "internal_fees", "broker_fees", "fee_variance", "cash_variance",
    "initial_margin_required", "initial_margin_posted", "collateral", "margin_excess", "net_exposure",
]


@dataclass(frozen=True)
class InternalPosition:
    contract: str
    tenor: str
    exchange: str
    lots: int
    contract_multiplier: Decimal
    avg_entry_price: Decimal
    settle_price: Decimal
    initial_margin_per_lot: Decimal
    previous_settle_price: Decimal | None = None
    fees: Decimal = ZERO
    opening_lots: int | None = None
    trade_cost: Decimal | None = None

    @property
    def variation_margin(self) -> Decimal:
        if self.opening_lots is not None:
            opening_value = self.opening_lots * self.contract_multiplier * (self.previous_settle_price or ZERO)
            return self.net_exposure - opening_value - self.trade_cost
        basis = self.previous_settle_price if self.previous_settle_price is not None else self.avg_entry_price
        return self.lots * self.contract_multiplier * (self.settle_price - basis)

    @property
    def initial_margin_required(self) -> Decimal:
        return abs(self.lots) * self.initial_margin_per_lot

    @property
    def net_exposure(self) -> Decimal:
        return self.lots * self.contract_multiplier * self.settle_price


@dataclass(frozen=True)
class BrokerStatementRow:
    contract: str
    tenor: str
    exchange: str
    lots: int
    settle_price: Decimal
    variation_margin: Decimal
    fees: Decimal
    initial_margin: Decimal | None = None
    collateral: Decimal | None = None


@dataclass(frozen=True)
class ClearingTotals:
    internal_variation_margin: Decimal
    broker_variation_margin: Decimal
    variation_margin_variance: Decimal
    internal_fees: Decimal
    broker_fees: Decimal
    fee_variance: Decimal
    cash_variance: Decimal
    gross_cash_variance: Decimal
    initial_margin_required: Decimal
    initial_margin_posted: Decimal | None
    collateral: Decimal | None
    margin_excess: Decimal | None
    margin_utilization: Decimal | None
    net_exposure: Decimal
    open_break_count: int


@dataclass(frozen=True)
class ClearingReconciliation:
    lines: pd.DataFrame
    totals: ClearingTotals

    def to_csv(self) -> str:
        """Export the contract rows and an exact portfolio summary."""
        summary = asdict(self.totals)
        summary["row_type"] = "PORTFOLIO"
        rows = self.lines.to_dict("records")
        for row in rows:
            row["row_type"] = "CONTRACT"
            for field in KEYS:
                if row[field].startswith(("=", "+", "-", "@")):
                    row[field] = "'" + row[field]
        columns = ["row_type", *REPORT_COLUMNS]
        columns.extend(key for key in summary if key not in columns)
        return pd.DataFrame([*rows, summary], columns=columns, dtype=object).to_csv(index=False)


def _decimal(value, name, *, default=None, optional=False, nonnegative=False):
    if optional and (pd.isna(value) or (isinstance(value, str) and not value.strip())):
        return default
    try:
        amount = Decimal(str(value))
    except (ValueError, DecimalException) as exc:
        raise ValueError(f"{name} must be a finite decimal.") from exc
    if not amount.is_finite():
        raise ValueError(f"{name} must be a finite decimal.")
    if abs(amount.adjusted()) > CASH_CONTEXT.prec or amount.as_tuple().exponent < -CASH_CONTEXT.prec:
        raise ValueError(f"{name} is outside the supported decimal range.")
    if nonnegative and amount < 0:
        raise ValueError(f"{name} must be non-negative.")
    return amount


def _lots(value, name, optional=False):
    lots = _decimal(value, name, optional=optional)
    if lots is None:
        return None
    if lots != lots.to_integral_value():
        raise ValueError(f"{name} must be a signed integer.")
    return int(lots)


def _read_positions(frame, required, cls):
    name = "Internal" if cls is InternalPosition else "Broker"
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError(f"{name} input requires a table with unique column names.")
    if missing := [column for column in required if column not in frame]:
        raise ValueError(f"{name} columns missing: {', '.join(missing)}.")
    rows = {}
    for line_number, row in enumerate(frame.to_dict("records"), 2):
        key = tuple(row[field].strip().upper() if isinstance(row[field], str) else "" for field in KEYS)
        if not all(key):
            raise ValueError(f"{name} CSV line {line_number} requires contract, tenor and exchange text.")
        if key in rows:
            raise ValueError(f"Duplicate {name.lower()} position: {' / '.join(key)}.")
        try:
            lots = _lots(row["lots"], "lots")
            settle = _decimal(row["settle_price"], "settle_price")
            if cls is InternalPosition:
                multiplier = _decimal(row["contract_multiplier"], "contract_multiplier")
                if multiplier <= 0:
                    raise ValueError("contract_multiplier must be positive.")
                previous = _decimal(row.get("previous_settle_price"), "previous_settle_price", optional=True)
                opening_lots = _lots(row.get("opening_lots"), "opening_lots", optional=True)
                trade_cost = _decimal(row.get("trade_cost"), "trade_cost", optional=True)
                if (opening_lots is None) != (trade_cost is None):
                    raise ValueError("Supply opening_lots and trade_cost together.")
                if opening_lots and previous is None:
                    raise ValueError("Carried opening_lots require previous_settle_price.")
                position = InternalPosition(
                    *key, lots, multiplier, _decimal(row["avg_entry_price"], "avg_entry_price"), settle,
                    _decimal(row["initial_margin_per_lot"], "initial_margin_per_lot", nonnegative=True),
                    previous, _decimal(row.get("fees"), "fees", optional=True, default=ZERO),
                    opening_lots, trade_cost,
                )
            else:
                position = BrokerStatementRow(
                    *key, lots, settle, _decimal(row["variation_margin"], "variation_margin"),
                    _decimal(row["fees"], "fees"),
                    _decimal(row.get("initial_margin"), "initial_margin", optional=True, nonnegative=True),
                    _decimal(row.get("collateral"), "collateral", optional=True),
                )
        except ValueError as exc:
            raise ValueError(f"{name} CSV line {line_number}: {exc}") from exc
        rows[key] = position
    return rows


def _reconcile_line(key, internal, broker, price_tol, cash_tol):
    internal_vm = internal.variation_margin if internal else ZERO
    broker_vm = broker.variation_margin if broker else ZERO
    internal_fees = internal.fees if internal else ZERO
    broker_fees = broker.fees if broker else ZERO
    vm_variance = broker_vm - internal_vm
    fee_variance = broker_fees - internal_fees
    required = internal.initial_margin_required if internal else ZERO
    collateral = broker.collateral if broker else None
    if internal is None:
        breaks = ["MISSING_IN_INTERNAL"]
    elif broker is None:
        breaks = ["MISSING_IN_BROKER"]
    else:
        breaks = [label for mismatch, label in [
            (internal.lots != broker.lots, "LOT_MISMATCH"),
            (abs(broker.settle_price - internal.settle_price) > price_tol, "SETTLE_PRICE_BREAK"),
            (abs(vm_variance) > cash_tol, "VARIATION_MARGIN_BREAK"),
            (abs(fee_variance) > cash_tol, "FEE_BREAK"),
        ] if mismatch]
    return dict(zip(KEYS, key, strict=True), **{
        "status": breaks[0] if breaks else "MATCHED",
        "breaks": " | ".join(breaks),
        "internal_lots": internal.lots if internal else None,
        "broker_lots": broker.lots if broker else None,
        "previous_settle_price": internal.previous_settle_price if internal else None,
        "opening_lots": internal.opening_lots if internal else None,
        "trade_cost": internal.trade_cost if internal else None,
        "internal_settle_price": internal.settle_price if internal else None,
        "broker_settle_price": broker.settle_price if broker else None,
        "internal_variation_margin": internal_vm,
        "broker_variation_margin": broker_vm,
        "variation_margin_variance": vm_variance,
        "internal_fees": internal_fees,
        "broker_fees": broker_fees,
        "fee_variance": fee_variance,
        "cash_variance": vm_variance - fee_variance,
        "initial_margin_required": required,
        "initial_margin_posted": broker.initial_margin if broker else None,
        "collateral": collateral,
        "margin_excess": collateral - required if collateral is not None else None,
        "net_exposure": internal.net_exposure if internal else ZERO,
    })


def _broker_total(broker_rows, field):
    amounts = [getattr(row, field) for row in broker_rows]
    return sum(amounts, ZERO) if amounts and all(amount is not None for amount in amounts) else None


def reconcile_clearing_statement(
    internal_df: pd.DataFrame, broker_df: pd.DataFrame, price_tol=1e-6, cash_tol=0.01,
) -> ClearingReconciliation:
    """Return contract reconciliation lines and portfolio totals as exact Decimals.

    Supply one consolidated line per contract, tenor and exchange, all in USD.
    Use the previous settlement for carried lots and leave it blank for a new
    position opened at the average entry price. For an intraday-traded line,
    use opening_lots and trade_cost (sum of signed trade lots × multiplier ×
    fill price) to capture fill-to-settle P&L, including positions closed flat.
    Fees are charges (rebates are negative). Reported collateral is after VM
    and fees. Cash variance is broker net cash minus desk net cash.
    Tolerances are inclusive.
    """
    price_tol = _decimal(price_tol, "price_tol", nonnegative=True)
    cash_tol = _decimal(cash_tol, "cash_tol", nonnegative=True)
    internal = _read_positions(internal_df, INTERNAL_REQUIRED, InternalPosition)
    broker = _read_positions(broker_df, BROKER_REQUIRED, BrokerStatementRow)
    try:
        with localcontext(CASH_CONTEXT):
            lines = [_reconcile_line(key, internal.get(key), broker.get(key), price_tol, cash_tol)
                     for key in sorted(internal.keys() | broker.keys())]
            fields = ("internal_variation_margin", "broker_variation_margin", "variation_margin_variance",
                      "internal_fees", "broker_fees", "fee_variance", "cash_variance",
                      "initial_margin_required", "net_exposure")
            totals = {field: sum((line[field] for line in lines), ZERO) for field in fields}
            totals["gross_cash_variance"] = sum((abs(line["cash_variance"]) for line in lines), ZERO)
            totals["initial_margin_posted"] = _broker_total(broker.values(), "initial_margin")
            collateral = _broker_total(broker.values(), "collateral")
            totals["collateral"] = collateral
            required = totals["initial_margin_required"]
            totals["margin_excess"] = collateral - required if collateral is not None else None
    except DecimalException as exc:
        raise ValueError("Input values exceed the precision supported for exact clearing cash.") from exc
    with localcontext(Context(prec=28)):
        totals["margin_utilization"] = required / collateral if collateral is not None and collateral > 0 else None
    totals["open_break_count"] = sum(line["status"] != "MATCHED" for line in lines)
    return ClearingReconciliation(pd.DataFrame(lines, columns=REPORT_COLUMNS, dtype=object), ClearingTotals(**totals))


def sample_clearing_datasets(with_breaks: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Illustrative dry-bulk statements in one-day lots, with two break lines by default."""
    internal = pd.DataFrame([
        ("C5TC", "2027-01", "SGX", 240, 1, "20050", "20780", "2100", "20200", "38.40", None, None),
        ("P5TC", "2027-02", "SGX", -140, 1, "14180", "14650", "1450", "14650", "23.80", None, None),
        ("S10TC", "2027-01", "EEX", 120, 1, "11750", "12040", "1200", "11990", "19.20", 60, "720000"),
    ], columns=[*INTERNAL_REQUIRED, "previous_settle_price", "fees", "opening_lots", "trade_cost"], dtype=object)
    broker = pd.DataFrame([
        ("C5TC", "2027-01", "SGX", 240, "20780", "139200", "38.40", "504000", "640000"),
        ("P5TC", "2027-02", "SGX", -141 if with_breaks else -140, "14650", "0",
         "23.97" if with_breaks else "23.80", "204450" if with_breaks else "203000", "275000"),
        ("S10TC", "2027-01", "EEX", 120, "12040.25" if with_breaks else "12040",
         "5430" if with_breaks else "5400", "19.20", "144000", "180000"),
    ], columns=[*BROKER_REQUIRED, "initial_margin", "collateral"])
    return internal, broker


def sample_clearing_replay() -> tuple[Decimal, Decimal]:
    """Replay the sample desk book and return its provisional and finalized close VM in USD."""
    internal, _ = sample_clearing_datasets()
    positions = _read_positions(internal, INTERNAL_REQUIRED, InternalPosition).values()
    opening = {
        row.contract: OpeningPosition(
            int((row.lots if row.opening_lots is None else row.opening_lots) * row.contract_multiplier),
            int(row.previous_settle_price * 100),
        )
        for row in positions
    }
    marks = {row.contract: int(row.settle_price * 100) for row in positions}
    replay = RiskReplay(opening, {}, close_minute=2)
    for row in positions:
        symbol = row.contract
        replay.ingest(PriceEvent(f"indicative-{symbol}", 1, symbol, marks[symbol] - 100))
        if row.opening_lots is not None:
            quantity = int(row.lots * row.contract_multiplier) - opening[symbol].quantity
            fill_cents = int(row.trade_cost * 100 / quantity)
            replay.ingest(TradeEvent(f"fill-{symbol}", 1, symbol, quantity, fill_cents))
    last = "S10TC"
    for symbol in sorted(marks.keys() - {last}):
        replay.ingest(PriceEvent(f"close-{symbol}", 2, symbol, marks[symbol]))
    before = replay.snapshots[-1]
    # The close initially carries the indicative S10TC mark. The late
    # settlement has event time before the closing cutoff.
    replay.ingest(PriceEvent(f"settle-{last}", 1, last, marks[last]))
    return Decimal(before.pnl_cents).scaleb(-2), Decimal(replay.snapshots[-1].pnl_cents).scaleb(-2)
