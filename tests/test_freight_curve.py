import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from common.freight_curve import (
    curve_metrics,
    sample_dry_bulk_curves,
    simulate_ffa_monthly_settlement,
)


@pytest.mark.parametrize(("prices", "regime"), [
    ([100, 110, 120], "Contango"),
    ([120, 110, 100], "Backwardation"),
    ([100, 110, 100], "Flat"),
])
def test_curve_metrics_use_actual_maturity_gap(prices, regime):
    curve = pd.DataFrame({
        "tenor": ["M1", "M2", "Cal"],
        "days_to_maturity": [20, 52, 559],
        "price": prices,
    })
    result = curve_metrics(curve.iloc[::-1])
    assert result["front_to_back_slope"] == prices[-1] - prices[0]
    assert result["calendar_spread"] == prices[0] - prices[1]
    assert result["annualized_roll_yield"] == pytest.approx((prices[0] / prices[1] - 1) * 365 / 32)
    assert result["regime"] == regime


@pytest.mark.parametrize(("column", "value"), [
    ("tenor", "M1"),
    ("days_to_maturity", 30),
    ("price", 0),
    ("price", float("nan")),
])
def test_invalid_curve_quotes_are_rejected(column, value):
    curve = sample_dry_bulk_curves()["C5TC"]
    curve.loc[1, column] = value
    with pytest.raises(ValueError):
        curve_metrics(curve)


def test_sample_curves_cover_freight_tenors_and_both_curve_regimes():
    curves = sample_dry_bulk_curves()
    assert set(curves) == {"C5TC", "P5TC"}
    for curve in curves.values():
        assert list(curve["tenor"]) == ["M1", "M2", "M3", "Q1", "Q2", "Cal"]
    assert curve_metrics(curves["C5TC"])["regime"] == "Backwardation"
    assert curve_metrics(curves["P5TC"])["regime"] == "Contango"


def test_ffa_sample_marks_converge_to_arithmetic_average():
    spot = pd.Series([100, 120, 115, 95], index=pd.bdate_range("2025-01-27", periods=4))
    result = simulate_ffa_monthly_settlement(spot, contract_price=100, days_in_month=4)
    assert result.index.equals(spot.index)
    assert result["accrued_average"].tolist() == pytest.approx([100, 110, 335 / 3, 107.5])
    assert result["remaining_exposure_weight"].tolist() == [0.75, 0.5, 0.25, 0]
    assert result["mark_to_market"].tolist() == [0, 15, 12.5, 7.5]
    assert result["realized_volatility_decay"].iloc[2] == pytest.approx(
        0.25 * pd.Series([20, -5]).std()
    )
    assert result["realized_volatility_decay"].iloc[-1] == 0


def test_partial_settlement_ignores_future_fixings_and_shock_exposure_decays():
    spot = pd.Series([100, 100, 100, 100, 100])
    early_shock = pd.Series([100, 125, 125, 125, 125])
    late_shock = pd.Series([100, 100, 100, 100, 125])
    paths = [simulate_ffa_monthly_settlement(path, 100, 5) for path in (spot, early_shock, late_shock)]
    assert [path["mark_to_market"].iloc[-1] for path in paths] == [0, 20, 5]
    assert_frame_equal(paths[0].iloc[:4], paths[2].iloc[:4])
    assert_frame_equal(paths[1].iloc[:2], simulate_ffa_monthly_settlement(early_shock.iloc[:2], 100, 5))


@pytest.mark.parametrize(("spot", "publication_days"), [
    (pd.Series(dtype=float), 20),
    (pd.Series([100, 101]), 1),
    (pd.Series([100, float("inf")]), 2),
    (pd.Series([100, 101], index=[1, 0]), 2),
    (pd.Series([100]), 0),
])
def test_invalid_month_fixings_are_rejected(spot, publication_days):
    with pytest.raises(ValueError):
        simulate_ffa_monthly_settlement(spot, 100, publication_days)


def test_curve_schema_error_names_missing_columns():
    with pytest.raises(ValueError, match="Missing curve columns price, days_to_maturity"):
        curve_metrics(pd.DataFrame({"tenor": ["M1", "M2"]}))
