from decimal import Decimal, localcontext
from io import StringIO

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from common import data
from common.clearing_recon import (
    reconcile_clearing_statement,
    sample_clearing_datasets,
    sample_clearing_replay,
)

D = Decimal


@pytest.mark.parametrize("broken", [False, True])
def test_sample_reconciles_signed_risk_cash_and_margin(broken):
    result = reconcile_clearing_statement(*sample_clearing_datasets(with_breaks=broken))
    totals = result.totals
    lines = result.lines.set_index("contract")

    assert lines.loc["C5TC", "status"] == "MATCHED"
    assert lines.loc["C5TC", "internal_variation_margin"] == D("139200")
    assert lines.loc["P5TC", "net_exposure"] == D("-2051000")
    assert lines.loc["P5TC", "initial_margin_required"] == D("203000")
    assert lines.loc["S10TC", "internal_variation_margin"] == D("5400")
    assert totals.internal_variation_margin == D("144600")
    assert totals.net_exposure == D("4381000")
    assert totals.initial_margin_required == D("851000")
    assert totals.initial_margin_posted == D("852450" if broken else "851000")
    assert totals.collateral == D("1095000")
    assert totals.margin_excess == D("244000")
    assert totals.margin_utilization == D("851000") / D("1095000")

    assert totals.cash_variance == (totals.broker_variation_margin - totals.broker_fees
                                    - (totals.internal_variation_margin - totals.internal_fees))
    assert totals.cash_variance == lines["cash_variance"].sum()
    assert totals.open_break_count == (2 if broken else 0)
    if broken:
        assert lines.loc["P5TC", "internal_lots"] == -140
        assert lines.loc["P5TC", "broker_lots"] == -141
        assert lines.loc["P5TC", "breaks"] == "LOT_MISMATCH | FEE_BREAK"
        assert lines.loc["S10TC", "breaks"] == "SETTLE_PRICE_BREAK | VARIATION_MARGIN_BREAK"
        assert totals.cash_variance == D("29.83")
        assert totals.gross_cash_variance == D("30.17")
    else:
        assert (lines["status"] == "MATCHED").all()
        assert totals.cash_variance == totals.gross_cash_variance == D("0.00")

    export = pd.read_csv(StringIO(result.to_csv()), dtype=str, keep_default_na=False)
    summary = export.iloc[-1]
    assert summary["row_type"] == "PORTFOLIO"
    assert summary["cash_variance"] == ("29.83" if broken else "0.00")
    assert summary["open_break_count"] == ("2" if broken else "0")


def test_statement_outer_match_uses_all_key_fields_and_preserves_cash_sign():
    internal, broker = sample_clearing_datasets(with_breaks=False)
    broker.loc[0, "contract"] = " c5tc "
    broker.loc[0, "exchange"] = " sgx "
    broker.loc[2, "exchange"] = "SGX"
    result = reconcile_clearing_statement(internal, broker)
    lines = result.lines.set_index(["contract", "tenor", "exchange"])
    assert lines.loc[("C5TC", "2027-01", "SGX"), "status"] == "MATCHED"
    assert lines.loc[("S10TC", "2027-01", "EEX"), "status"] == "MISSING_IN_BROKER"
    assert lines.loc[("S10TC", "2027-01", "SGX"), "status"] == "MISSING_IN_INTERNAL"
    assert lines.loc[("S10TC", "2027-01", "EEX"), "cash_variance"] == D("-5380.80")
    assert lines.loc[("S10TC", "2027-01", "SGX"), "cash_variance"] == D("5380.80")
    assert result.totals.cash_variance == D("0")
    assert result.totals.gross_cash_variance == D("10761.60")
    assert result.totals.open_break_count == 2


def test_cash_and_price_tolerance_boundary_uses_decimal_and_keeps_actual_residuals():
    internal, broker = sample_clearing_datasets(with_breaks=False)
    broker.loc[0, ["settle_price", "variation_margin", "fees"]] = ["20780.000001", "139200.01", "38.39"]
    with localcontext() as context:
        context.prec = 8
        result = reconcile_clearing_statement(internal, broker)
    assert result.lines.loc[0, "status"] == "MATCHED"
    assert result.totals.cash_variance == D("0.02")
    broker.loc[0, ["settle_price", "variation_margin", "fees"]] = [
        "20780.00000101", "139200.0101", "38.3899",
    ]
    result = reconcile_clearing_statement(internal, broker)
    assert result.lines.loc[0, "breaks"] == "SETTLE_PRICE_BREAK | VARIATION_MARGIN_BREAK | FEE_BREAK"


def test_flattened_position_keeps_realized_daily_variation_margin():
    internal, broker = (rows.iloc[[2]].copy() for rows in sample_clearing_datasets(False))
    internal.loc[2, ["lots", "opening_lots", "trade_cost"]] = [0, 60, "-720000"]
    broker.loc[2, ["lots", "variation_margin", "initial_margin", "collateral"]] = [0, "600", "0", "0"]
    totals = reconcile_clearing_statement(internal, broker).totals
    assert totals.internal_variation_margin == D("600")
    assert totals.initial_margin_required == totals.net_exposure == totals.cash_variance == D("0")
    assert totals.collateral == totals.margin_excess == D("0")
    assert totals.margin_utilization is None


def test_new_short_basis_and_missing_collateral_and_posted_margin():
    internal, broker = (rows.iloc[[1]].copy() for rows in sample_clearing_datasets(False))
    internal.loc[1, ["avg_entry_price", "previous_settle_price"]] = ["14700.001", ""]
    broker.loc[1, "variation_margin"] = "7000.140"
    result = reconcile_clearing_statement(internal, broker.drop(columns=["collateral", "initial_margin"]))
    assert result.totals.internal_variation_margin == D("7000.140")
    assert result.totals.cash_variance == D("0")
    assert result.totals.collateral is result.totals.margin_utilization is None
    assert result.totals.margin_excess is result.totals.initial_margin_posted is None
    broker.loc[1, "collateral"] = "101500.00"
    result = reconcile_clearing_statement(internal, broker)
    assert result.totals.margin_excess == D("-101500.00")
    assert result.totals.margin_utilization == D("2")


@pytest.mark.parametrize(("column", "bad", "message"), [
    ("lots", "1.5", "signed integer"),
    ("lots", "1e9999", "supported decimal range"),
    ("settle_price", "Infinity", "finite decimal"),
    ("contract_multiplier", "-1", "positive"),
    ("initial_margin_per_lot", "-5", "non-negative"),
    ("opening_lots", 1, "opening_lots and trade_cost together"),
])
def test_invalid_position_values_fail_with_field_diagnosis(column, bad, message):
    internal, broker = sample_clearing_datasets(False)
    internal.loc[0, column] = bad
    with pytest.raises(ValueError, match=message):
        reconcile_clearing_statement(internal, broker)


def test_duplicate_keys_are_rejected_after_normalization():
    internal, broker = sample_clearing_datasets(False)
    duplicate = internal.iloc[[0]].copy()
    duplicate.loc[0, "contract"] = " c5tc "
    with pytest.raises(ValueError, match="Duplicate internal position: C5TC / 2027-01 / SGX"):
        reconcile_clearing_statement(pd.concat([internal, duplicate]), broker)


def test_sample_replay_restates_close_to_desk_vm():
    before, after = sample_clearing_replay()
    result = reconcile_clearing_statement(*sample_clearing_datasets(False))
    assert before == D("144480.00")
    assert after == D("144600.00") == result.totals.internal_variation_margin


def test_clearing_tab_and_replay_are_available_without_market_prices(monkeypatch):
    def unexpected_fetch(*args, **kwargs):
        pytest.fail("The clearing workflow must run independently of market price downloads.")

    monkeypatch.setattr(data, "get_price_data", unexpected_fetch)
    app = AppTest.from_file("streamlit_app.py", default_timeout=20)
    app._page_hash = calc_hash("risk-wall")
    app.session_state["risk_wall_tab"] = "Clearing & margin recon"
    app.run()

    assert not app.exception
    assert app.tabs[-1].label == "Clearing & margin recon"
    assert next(metric.value for metric in app.metric if metric.label == "Total Cash Variance") == "$29.83"
    assert app.dataframe[-1].value.iloc[-1]["Amount"] == "$0.00"
    assert app.get("download_button")[0].proto.label == "Download daily reconciliation CSV"

    app.radio(key="clearing_source").set_value("Clean FFA sample").run()
    assert not app.exception
    assert next(metric.value for metric in app.metric if metric.label == "Open Breaks Count") == "0"
    app.radio(key="clearing_source").set_value("Upload CSVs").run()
    assert not app.exception
    internal, broker = sample_clearing_datasets(False)
    broker.loc[0, "fees"] = "38.409999999999999999"
    internal_upload = app.file_uploader(key="internal_clearing_csv")
    broker_upload = app.file_uploader(key="broker_clearing_csv")
    internal_upload.set_value(("internal.csv", internal.to_csv(index=False).encode(), "text/csv"))
    broker_upload.set_value(("broker.csv", broker.to_csv(index=False).encode(), "text/csv"))
    app.run()
    assert not app.exception and not app.error
    assert app.dataframe[0].value.iloc[0]["cash_variance"] == "-0.009999999999999999"

    app.file_uploader(key="broker_clearing_csv").set_value(
        ("malformed.csv", b"too,short\nfirst,second,third", "text/csv"),
    ).run()
    assert not app.exception
    assert "must have 2 fields" in app.error[0].value
