import numpy as np
import pandas as pd
import pytest

from common.options import (
    build_final_df,
    calculate_black76_price_and_greeks,
    calculate_greeks,
    calculate_max_pain,
    implied_volatility_black76,
    process_nse_data,
)


class TestCalculateGreeks:
    def test_call_delta_between_zero_and_one(self):
        greeks = calculate_greeks(S=100, K=100, T=0.25, r=0.07, iv=0.2, option_type="call")
        assert 0 < greeks["Delta"] < 1

    def test_put_delta_between_minus_one_and_zero(self):
        greeks = calculate_greeks(S=100, K=100, T=0.25, r=0.07, iv=0.2, option_type="put")
        assert -1 < greeks["Delta"] < 0

    def test_put_call_delta_parity(self):
        # call delta - put delta = 1 for identical parameters
        call = calculate_greeks(S=100, K=105, T=0.5, r=0.07, iv=0.3, option_type="call")
        put = calculate_greeks(S=100, K=105, T=0.5, r=0.07, iv=0.3, option_type="put")
        assert call["Delta"] - put["Delta"] == pytest.approx(1.0)

    def test_gamma_and_vega_shared_between_call_and_put(self):
        call = calculate_greeks(S=100, K=95, T=0.5, r=0.07, iv=0.25, option_type="call")
        put = calculate_greeks(S=100, K=95, T=0.5, r=0.07, iv=0.25, option_type="put")
        assert call["Gamma"] == pytest.approx(put["Gamma"])
        assert call["Vega"] == pytest.approx(put["Vega"])

    def test_deep_itm_call_delta_approaches_one(self):
        greeks = calculate_greeks(S=200, K=100, T=0.1, r=0.07, iv=0.2, option_type="call")
        assert greeks["Delta"] > 0.99

    def test_theta_is_negative_for_atm_options(self):
        call = calculate_greeks(S=100, K=100, T=0.25, r=0.07, iv=0.2, option_type="call")
        assert call["Theta"] < 0

    @pytest.mark.parametrize("S,K,T,iv", [
        (0, 100, 0.25, 0.2),   # zero spot
        (100, 100, 0, 0.2),    # expired
        (100, 100, -0.1, 0.2), # past expiry
        (100, 100, 0.25, 0),   # zero volatility
    ])
    def test_degenerate_inputs_return_zero_greeks(self, S, K, T, iv):
        greeks = calculate_greeks(S=S, K=K, T=T, r=0.07, iv=iv)
        assert greeks == {"Delta": 0, "Gamma": 0, "Theta": 0, "Vega": 0}


class TestCalculateMaxPain:
    def test_max_pain_on_symmetric_chain(self):
        # OI concentrated so that the middle strike minimizes writer payout
        df = pd.DataFrame({
            "CE_OI": [100, 100, 100],
            "PE_OI": [100, 100, 100],
        }, index=[90, 100, 110])
        assert calculate_max_pain(df) == 100

    def test_heavy_low_strike_puts_are_worthless_above_their_strike(self):
        # Puts pay max(K-S, 0). These puts are worthless at every candidate
        # settlement and must not pull the result down to 90.
        df = pd.DataFrame({
            "CE_OI": [10, 10, 10],
            "PE_OI": [10000, 10, 10],
        }, index=[90, 100, 110])
        assert calculate_max_pain(df) == 100

    @pytest.mark.parametrize("calls,puts,expected", [
        ([10000, 10, 10], [10, 10, 10], 90),
        ([10, 10, 10], [10, 10, 10000], 110),
    ])
    def test_asymmetric_payoffs_use_the_correct_call_and_put_direction(self, calls, puts, expected):
        df = pd.DataFrame({"CE_OI": calls, "PE_OI": puts}, index=[90, 100, 110])
        assert calculate_max_pain(df) == expected

    def test_missing_columns_returns_zero(self):
        assert calculate_max_pain(pd.DataFrame({"other": [1]})) == 0

    def test_empty_chain_returns_zero(self):
        df = pd.DataFrame({"CE_OI": [], "PE_OI": []})
        assert calculate_max_pain(df) == 0


class TestProcessNseData:
    EXPIRY = "01-Jan-2030"

    def _record(self, expiry_key):
        leg = {
            "strikePrice": 24000, "lastPrice": 100.0, "impliedVolatility": 12.0,
            "openInterest": 500, "changeinOpenInterest": 25, "totalTradedVolume": 1000,
        }
        return {expiry_key: self.EXPIRY, "strikePrice": 24000, "CE": dict(leg), "PE": dict(leg)}

    @pytest.mark.parametrize("expiry_key", ["expiryDate", "expiryDates"])
    def test_accepts_legacy_and_v3_row_keys(self, expiry_key):
        # Legacy option-chain-indices rows carry "expiryDate";
        # option-chain-v3 rows carry "expiryDates".
        data = {"records": {"data": [self._record(expiry_key)]}}
        df = process_nse_data(data, self.EXPIRY, current_price=24000)
        assert list(df.index) == [24000]
        assert df.loc[24000, "CE_OI"] == 500
        assert df.loc[24000, "PE_LTP"] == 100.0

    def test_other_expiries_are_filtered_out(self):
        record = self._record("expiryDates")
        record["expiryDates"] = "08-Jan-2030"
        data = {"records": {"data": [record]}}
        assert process_nse_data(data, self.EXPIRY, current_price=24000).empty

    def test_no_string_columns_in_chain(self):
        # The combined chain is formatted numerically in the UI, so it must
        # not contain string columns like the old CE_Type/PE_Type.
        data = {"records": {"data": [self._record("expiryDates")]}}
        df = process_nse_data(data, self.EXPIRY, current_price=24000)
        assert all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes)


class TestBuildFinalDf:
    def test_empty_list_returns_empty_df(self):
        assert build_final_df([], "01-Jan-2026").empty

    def test_combines_calls_and_puts_by_strike(self):
        options = [
            {"Type": "CE", "Strike": 100, "LTP": 5.0, "IV": 20.0, "OI": 10,
             "Chg_OI": 1, "Volume": 3, "Delta": 0.5, "Gamma": 0.01, "Theta": -0.1, "Vega": 0.2},
            {"Type": "PE", "Strike": 100, "LTP": 4.0, "IV": 22.0, "OI": 12,
             "Chg_OI": 2, "Volume": 5, "Delta": -0.5, "Gamma": 0.01, "Theta": -0.1, "Vega": 0.2},
            {"Type": "CE", "Strike": 110, "LTP": 1.0, "IV": 25.0, "OI": 7,
             "Chg_OI": 0, "Volume": 1, "Delta": 0.2, "Gamma": 0.02, "Theta": -0.05, "Vega": 0.1},
        ]
        df = build_final_df(options, "01-Jan-2026")
        assert list(df.index) == [100, 110]
        assert df.loc[100, "CE_LTP"] == 5.0
        assert df.loc[100, "PE_LTP"] == 4.0
        # Strike 110 has no put — filled with 0, not NaN
        assert df.loc[110, "PE_LTP"] == 0
        assert not df.isna().any().any()


@pytest.mark.parametrize(("F", "K", "r"), [(96, 103, 0.04), (120, 96, -0.02), (110, 110, 0.0)])
def test_black76_put_call_parity(F, K, r):
    T, iv = 0.7, 0.32
    call = calculate_black76_price_and_greeks(F, K, T, r, iv)
    put = calculate_black76_price_and_greeks(F, K, T, r, iv, "put")
    assert call["Price"] - put["Price"] == pytest.approx(np.exp(-r * T) * (F - K), abs=1e-12)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_black76_greeks_against_finite_differences(option_type):
    F, K, T, r, iv = 104.0, 100.0, 0.4, 0.05, 0.28
    values = calculate_black76_price_and_greeks(F, K, T, r, iv, option_type)

    def price(forward=F, expiry=T, volatility=iv):
        return calculate_black76_price_and_greeks(forward, K, expiry, r, volatility, option_type)["Price"]

    price_step, parameter_step = 0.01, 1e-5
    up, down = price(forward=F + price_step), price(forward=F - price_step)
    assert values["Delta"] == pytest.approx((up - down) / (2 * price_step), rel=1e-6)
    assert values["Gamma"] == pytest.approx((up - 2 * values["Price"] + down) / price_step ** 2, rel=1e-5)
    early, late = price(expiry=T + parameter_step), price(expiry=T - parameter_step)
    assert values["Theta"] == pytest.approx((late - early) / (2 * parameter_step), rel=1e-6)
    high, low = price(volatility=iv + parameter_step), price(volatility=iv - parameter_step)
    assert values["Vega"] == pytest.approx((high - low) / (2 * parameter_step), rel=1e-6)


@pytest.mark.parametrize(("F", "K", "T", "iv"), [
    (94, 100, 0.75, 0.22),
    (107, 100, 0.1, 0.4),
    (100, 100, 1e-4, 1e-8),
    (99, 100, 0.25, 6.5),
])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_black76_iv_round_trip(F, K, T, iv, option_type):
    r = 0.03
    price = calculate_black76_price_and_greeks(F, K, T, r, iv, option_type)["Price"]
    recovered = implied_volatility_black76(price, F, K, T, r, option_type)
    assert recovered == pytest.approx(iv, rel=1e-6)
    assert calculate_black76_price_and_greeks(F, K, T, r, recovered, option_type)["Price"] == pytest.approx(price)


@pytest.mark.parametrize(("F", "K", "T", "iv", "option_type", "intrinsic"), [
    (110, 100, 0, 0.3, "call", 10),
    (95, 100, -0.2, 0.3, "put", 5),
    (115, 100, 0.5, 0, "call", 15),
    (115, 100, 0.5, -0.1, "call", 15),
    (0, 100, 0.5, 0.3, "put", 100),
    (115, 0, 0.5, 0.3, "call", 115),
    (-10, 100, 0.5, 0.3, "put", 110),
])
def test_black76_deterministic_boundaries(F, K, T, iv, option_type, intrinsic):
    r = 0.1
    value = calculate_black76_price_and_greeks(F, K, T, r, iv, option_type)
    assert value["Price"] == pytest.approx(intrinsic * np.exp(-r * max(0, T)))
    assert all(np.isfinite(list(value.values())))
    assert value["Gamma"] == value["Vega"] == 0


def test_black76_iv_bounds_and_zero_vol():
    F, K, T, r = 105.0, 100.0, 0.5, 0.03
    intrinsic = calculate_black76_price_and_greeks(F, K, T, r, 0)["Price"]
    assert implied_volatility_black76(intrinsic, F, K, T, r) == 0
    assert implied_volatility_black76(intrinsic - 0.01, F, K, T, r) is None
    assert implied_volatility_black76(F, F, K, T, r) is None
    assert implied_volatility_black76(intrinsic, F, K, 0, r) is None


def test_black76_reports_unrepresentable_discount_factor():
    with pytest.raises(ValueError, match="discount factor"):
        calculate_black76_price_and_greeks(100, 100, 10, -100, 0.2)
    assert implied_volatility_black76(5, 100, 100, 10, -100) is None
