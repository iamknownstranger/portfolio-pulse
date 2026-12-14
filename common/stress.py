"""Deterministic fractional-return stress and fee-aware backtest diagnostics.

Risk measures are one-day loss fractions; volatility and its component
contributions are annualized using 252 trading days. Immediate scenario shocks
are separate from the transformed historical daily return distribution.
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from common.ai_schemas import StressScenarioSpec
from common.backtesting import LONG_SHORT, validation_windows
from common.portfolio import TRADING_DAYS, analyze_portfolio, performance_stats


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _sqrt_psd(matrix, inverse=False):
    vals, vecs = np.linalg.eigh((matrix + matrix.T) / 2)
    vals = np.maximum(vals, 0.0)
    if inverse:
        scale = np.zeros_like(vals)
        mask = vals > max(vals.max(initial=0) * 1e-12, 1e-20)
        scale[mask] = 1 / np.sqrt(vals[mask])
    else:
        scale = np.sqrt(vals)
    return (vecs * scale) @ vecs.T


def _risk(returns, covariance, weights):
    r = np.asarray(returns, dtype=float)
    sigma = np.sqrt(max(float(weights @ covariance @ weights), 0.0))
    mean = float(r.mean())
    q = float(np.quantile(r, .05))
    return {"annualized_volatility": float(sigma * np.sqrt(TRADING_DAYS)),
            "parametric_var_95": max(0.0, -mean + 1.6448536269514722 * sigma),
            "parametric_cvar_95": max(0.0, -mean + 2.0627128075074253 * sigma),
            "historical_var_95": max(0.0, -q),
            "historical_cvar_95": max(0.0, -float(r[r <= q].mean()))}


def _contributions(cov, weights):
    sigma = np.sqrt(max(float(weights @ cov @ weights), 0.0))
    if sigma <= 1e-15:
        return np.zeros(len(weights))
    return weights * (cov @ weights) / sigma * np.sqrt(TRADING_DAYS)


def apply_macro_stress(prices_df, weights, scenario: StressScenarioSpec) -> dict:
    """Apply fractional asset shocks and covariance stress to a rebalanced portfolio.

    Shocks must be in [-1, 10], correlation shift in [0, 1], and volatility
    multiplier in [0, 10]. Historical deviations are whitened with a PSD
    pseudoinverse and recolored to the stressed covariance; the historical mean
    is retained. Singular covariance cannot create unobserved return directions.
    """
    if not isinstance(scenario, StressScenarioSpec):
        raise TypeError("scenario must be a StressScenarioSpec")
    p = analyze_portfolio(prices_df, weights)
    symbols = list(p.asset_returns.columns)
    if not prices_df.columns.is_unique:
        raise ValueError("Asset names must be unique.")
    unknown = set(scenario.asset_shocks) - set(symbols)
    if unknown:
        raise ValueError(f"Unknown shock assets: {sorted(unknown)}")
    vals = [scenario.default_shock, *scenario.asset_shocks.values()]
    if any(not np.isfinite(x) or not -1 <= x <= 10 for x in vals):
        raise ValueError("Asset shocks must be finite and between -1 and 10.")
    if not np.isfinite(scenario.correlation_shift) or not 0 <= scenario.correlation_shift <= 1:
        raise ValueError("Correlation shift must be between 0 and 1.")
    if not np.isfinite(scenario.volatility_multiplier) or not 0 <= scenario.volatility_multiplier <= 10:
        raise ValueError("Volatility multiplier must be between 0 and 10.")
    x = p.asset_returns.to_numpy(dtype=float)
    w = p.weights.to_numpy(dtype=float)
    cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    std = np.sqrt(np.maximum(np.diag(cov), 0))
    stressed_cov = ((1 - scenario.correlation_shift) * cov + scenario.correlation_shift * np.outer(std, std)) * scenario.volatility_multiplier ** 2
    eig, vec = np.linalg.eigh((stressed_cov + stressed_cov.T) / 2)
    stressed_cov = (vec * np.maximum(eig, 0)) @ vec.T
    centered = x - x.mean(axis=0)
    transformed = centered @ _sqrt_psd(cov, inverse=True) @ _sqrt_psd(stressed_cov) + x.mean(axis=0)
    before = _risk(x @ w, cov, w)
    after = _risk(transformed @ w, stressed_cov, w)
    c0, c1 = _contributions(cov, w), _contributions(stressed_cov, w)
    return {"scenario": scenario.model_dump(),
            "immediate_shock_return": float(sum(p.weights[s] * scenario.asset_shocks.get(s, scenario.default_shock) for s in symbols)),
            "before": before, "after": after,
            "risk_contributions": {str(s): {"before": float(c0[i]), "after": float(c1[i]), "delta": float(c1[i] - c0[i])} for i, s in enumerate(symbols)},
            "stressed_covariance": {str(s): {str(t): float(stressed_cov[i, j]) for j, t in enumerate(symbols)} for i, s in enumerate(symbols)},
            "methodology": "Fractional one-day loss VaR/CVaR; normal parametric and empirical 5% tail. Volatility and covariance contributions annualized at 252 days. Immediate shock excluded from daily distribution. Historical centered returns whitened/recolored with PSD pseudoinverse; singular directions cannot be invented. Covariance is daily and eigenvalues floored at zero."}


def audit_backtest_result(result, *, prices=None, walk_forward=None, risk_free_rate=0.0) -> dict:
    """Audit ledger costs, FIFO realized closing fills, and chronological Sharpe.

    Turnover is total absolute traded notional divided by mean daily pre-trade
    equity (post-trade equity plus that day's trading costs). Open positions are
    marked only when ending prices are supplied. Short entries have negative
    basis plus entry fees; cash interest is separate.
    """
    if not np.isfinite(risk_free_rate) or risk_free_rate <= -1:
        raise ValueError("risk_free_rate must be finite and greater than -1")
    ledger = result.ledger
    commission = float(ledger["Commission"].sum())
    slippage = float(ledger["Slippage"].sum())
    total_notional = float(ledger["Notional"].sum())
    denominator = float((result.equity + result.costs.sum(axis=1).reindex(result.equity.index, fill_value=0)).mean())
    lots = defaultdict(deque)
    closing = []
    allows_short = result.config.strategy == LONG_SHORT
    for _, row in ledger.iterrows():
        asset = row["Asset"]
        quantity = abs(float(row["Units"]))
        if not quantity or row["Side"] not in ("Buy", "Sell"):
            continue
        side = 1 if row["Side"] == "Buy" else -1
        price_per_unit = float(row["Notional"]) / quantity
        fee_per_unit = float(row["Commission"] + row["Slippage"]) / quantity
        entries = lots[asset]
        remaining, realized = quantity, 0.0
        while remaining > 0 and entries and entries[0][0] * side < 0:
            units, basis_per_unit = entries[0]
            take = min(abs(units), remaining)
            realized += take * (-side * price_per_unit - basis_per_unit - fee_per_unit)
            remaining -= take
            if take == abs(units):
                entries.popleft()
            else:
                entries[0][0] += side * take
        if remaining < quantity:
            closing.append(realized)
        if side < 0 and not allows_short:
            if remaining > 1e-8:
                raise ValueError("Sell ledger exceeds known FIFO holdings")
        elif remaining:
            entries.append([side * remaining, side * price_per_unit + fee_per_unit])
    open_positions = {}
    for asset, entries in lots.items():
        units = sum(lot[0] for lot in entries)
        if abs(units) <= 1e-10:
            continue
        basis = sum(abs(lot[0]) * lot[1] for lot in entries)
        mark = None
        if prices is not None and asset in prices:
            available = prices.loc[:result.equity.index[-1], asset].dropna()
            if not available.empty:
                mark = float(available.iloc[-1]) * units - basis
        open_positions[str(asset)] = {"units": float(units), "cost_basis_including_entry_fees": float(basis), "unrealized_pnl": mark}
    magnitude = sum(abs(x) for x in closing)
    concentration = sum(sorted((abs(x) for x in closing), reverse=True)[:3]) / magnitude if magnitude else None
    diagnostic = {"mode": "unavailable", "folds": [], "mean_in_sample_sharpe": None, "mean_out_of_sample_sharpe": None, "sharpe_degradation": None}
    if walk_forward is not None:
        if prices is None:
            raise ValueError("prices are required for walk-forward in-sample diagnostics")
        if walk_forward.result is not result:
            raise ValueError("walk_forward.result must be the audited result")
        folds = []
        for _, fold in walk_forward.folds.iterrows():
            start, end = pd.Timestamp(fold["Train start"]), pd.Timestamp(fold["Decision / train end"])
            train = prices.loc[start:end, walk_forward.weights.columns]
            if train.empty or train.index[0] != start or train.index[-1] != end:
                raise ValueError("prices must cover each complete training window")
            weights = walk_forward.weights.loc[end]
            in_sharpe = _finite(performance_stats(analyze_portfolio(train, weights).returns, risk_free_rate)["sharpe"])
            path = result.equity.loc[end:pd.Timestamp(fold["Test end"])]
            out_sharpe = _finite(performance_stats(path.pct_change(fill_method=None).iloc[1:], risk_free_rate)["sharpe"])
            folds.append({"train_start": start.isoformat(), "train_end": end.isoformat(), "test_end": pd.Timestamp(fold["Test end"]).isoformat(), "in_sample_sharpe": in_sharpe, "out_of_sample_sharpe": out_sharpe})
        paired = [(f["in_sample_sharpe"], f["out_of_sample_sharpe"]) for f in folds if f["in_sample_sharpe"] is not None and f["out_of_sample_sharpe"] is not None]
        ins = float(np.mean([a for a, _ in paired])) if paired else None
        outs = float(np.mean([b for _, b in paired])) if paired else None
        diagnostic = {"mode": "walk_forward", "folds": folds, "mean_in_sample_sharpe": ins, "mean_out_of_sample_sharpe": outs, "sharpe_degradation": ins - outs if paired else None}
    else:
        windows = validation_windows(result.equity, risk_free_rate)
        if not windows.empty:
            ins, outs = _finite(windows.loc["Initial window", "Sharpe"]), _finite(windows.loc["Later holdout", "Sharpe"])
            diagnostic = {"mode": "fixed_strategy_chronological_holdout", "folds": [], "mean_in_sample_sharpe": ins, "mean_out_of_sample_sharpe": outs, "sharpe_degradation": ins - outs if ins is not None and outs is not None else None}
    return {"total_commission": commission, "total_slippage": slippage, "turnover_ratio": total_notional / denominator if denominator else None, "turnover_denominator": denominator, "realized_closing_pnl": float(sum(closing)), "top_3_trade_pnl_concentration": concentration, "open_positions": open_positions, "walk_forward": diagnostic, "methodology": "Costs are ledger sums; turnover is gross absolute traded notional / mean daily pre-trade equity. Closing-fill P&L uses FIFO entry basis including entry fees and subtracts exit fees. Top-three concentration is their share of absolute realized closing-fill P&L; open marks exclude exit costs and cash interest. Walk-forward training Sharpe assumes daily fixed-weight rebalancing without costs; out-of-sample uses actual equity including costs. Fixed-strategy holdout is not walk-forward fitting."}
