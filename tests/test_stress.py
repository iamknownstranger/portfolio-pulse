import json

import numpy as np
import pandas as pd
import pytest

from common.ai_schemas import StressScenarioSpec
from common.backtesting import BacktestConfig, run_backtest, walk_forward_allocation
from common.stress import apply_macro_stress, audit_backtest_result


def scenario(**kwargs):
    return StressScenarioSpec(name="shock", description="test", **kwargs)


def prices(n=100):
    t = np.arange(n)
    return pd.DataFrame({"A": 100 * np.exp(.001 * t + .03 * np.sin(t / 4)), "B": 90 * np.exp(.0005 * t + .02 * np.cos(t / 5))}, index=pd.date_range("2023-01-01", periods=n))


def test_stress_shock_covariance_and_contributions():
    result = apply_macro_stress(prices(), {"A": .6, "B": .4}, scenario(asset_shocks={"A": -.25}, default_shock=-.1, correlation_shift=.7, volatility_multiplier=1.5))
    assert result["immediate_shock_return"] == pytest.approx(-.19)
    cov = np.array([[result["stressed_covariance"][a][b] for b in ["A", "B"]] for a in ["A", "B"]])
    assert np.linalg.eigvalsh(cov).min() >= -1e-14
    assert sum(v["after"] for v in result["risk_contributions"].values()) == pytest.approx(result["after"]["annualized_volatility"])
    json.dumps(result, allow_nan=False)


def test_single_constant_asset_and_invalid_scenarios():
    p = pd.DataFrame({"A": [1., 1., 1., 1.]}, index=pd.date_range("2024-01-01", periods=4))
    result = apply_macro_stress(p, {"A": 1.}, scenario(volatility_multiplier=2.))
    assert result["after"]["annualized_volatility"] == 0
    assert result["after"]["historical_var_95"] == 0
    for invalid in (
        {"asset_shocks": {"Z": -.2}},
        {"default_shock": float("nan")},
        {"correlation_shift": 2.},
        {"volatility_multiplier": -1.},
    ):
        with pytest.raises(ValueError):
            apply_macro_stress(p, {"A": 1.}, scenario(**invalid))


def test_ledger_fifo_costs_and_turnover():
    p = prices()
    result = run_backtest(p, {"A": .5, "B": .5}, BacktestConfig(frequency="Weekly", commission_bps=5, slippage_bps=10))
    audit = audit_backtest_result(result, prices=p)
    assert audit["total_commission"] == pytest.approx(result.ledger["Commission"].sum())
    assert audit["total_slippage"] == pytest.approx(result.ledger["Slippage"].sum())
    assert audit["turnover_ratio"] == pytest.approx(result.ledger["Notional"].sum() / (result.equity + result.costs.sum(axis=1)).mean())
    assert audit["walk_forward"]["mode"] == "fixed_strategy_chronological_holdout"
    assert 0 <= audit["top_3_trade_pnl_concentration"] <= 1
    assert audit["open_positions"]
    json.dumps(audit, allow_nan=False)


def test_walk_forward_train_and_holdout():
    p = prices(100)
    wf = walk_forward_allocation(p, training_observations=30, test_observations=20)
    audit = audit_backtest_result(wf.result, prices=p, walk_forward=wf)
    assert audit["walk_forward"]["mode"] == "walk_forward"
    assert len(audit["walk_forward"]["folds"]) == len(wf.folds)
    assert audit["walk_forward"]["folds"][0]["train_end"] < audit["walk_forward"]["folds"][0]["test_end"]
    json.dumps(audit, allow_nan=False)


def test_fifo_realized_pnl_includes_both_sides_fees():
    from common.backtesting import simulate_targets

    p = pd.DataFrame({"A": [100., 100., 110., 120.]}, index=pd.date_range("2024-01-01", periods=4))
    targets = pd.DataFrame({"A": [1., 0., np.nan, np.nan]}, index=p.index)
    result = simulate_targets(p, targets, BacktestConfig(initial_capital=1000, commission_bps=100, slippage_bps=0))
    audit = audit_backtest_result(result, prices=p)
    buy, sell = result.ledger.iloc[0], result.ledger.iloc[1]
    expected = sell["Notional"] - sell["Commission"] - buy["Notional"] - buy["Commission"]
    assert audit["realized_closing_pnl"] == pytest.approx(expected)
    assert audit["top_3_trade_pnl_concentration"] == pytest.approx(1)
    assert audit["open_positions"] == {}


def test_fifo_audit_handles_short_entry_cover_and_flip_with_fees():
    from common.backtesting import simulate_targets

    p = pd.DataFrame({"A": [100., 100., 90., 95.]}, index=pd.date_range("2024-01-01", periods=4))
    targets = pd.DataFrame({"A": [-1., 1., np.nan, np.nan]}, index=p.index)
    result = simulate_targets(p, targets, BacktestConfig(
        strategy="Long/Short Trend", initial_capital=1000, commission_bps=100, slippage_bps=0,
    ))
    audit = audit_backtest_result(result, prices=p)
    entry, flip = result.ledger.iloc[0], result.ledger.iloc[1]
    # Only the short-cover portion of the reversal realizes P&L.
    cover_units = abs(entry["Units"])
    flip_fee = flip["Commission"] + flip["Slippage"]
    expected = cover_units * (100 - 90) - entry["Commission"] - flip_fee * cover_units / abs(flip["Units"])
    assert audit["realized_closing_pnl"] == pytest.approx(expected)
    assert audit["open_positions"]["A"]["units"] > 0
    open_pnl = audit["open_positions"]["A"]["unrealized_pnl"]
    assert result.equity.iloc[-1] - 1000 == pytest.approx(expected + open_pnl)
