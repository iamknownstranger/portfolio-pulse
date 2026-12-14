"""Deterministic dry bulk forward-curve and monthly settlement analytics."""

from math import isclose
from numbers import Integral

import numpy as np
import pandas as pd


def curve_metrics(curve_df: pd.DataFrame) -> dict[str, float | str]:
    """Analyze a curve with tenor, price, and days_to_maturity columns.

    M1 and M2 must be the two earliest maturities. The slope is back minus
    front in quote units, the calendar spread is M1 minus M2, and the
    annualized roll yield is a decimal using the calendar-day maturity gap.
    """
    numeric = ["price", "days_to_maturity"]
    columns = ["tenor", *numeric]
    missing = [name for name in columns if name not in curve_df]
    if missing:
        raise ValueError(f"Missing curve columns {', '.join(missing)}.")
    curve = curve_df[columns].copy()
    curve[numeric] = curve[numeric].apply(pd.to_numeric)
    curve = curve.sort_values("days_to_maturity")
    if (
        curve["tenor"].isna().any()
        or curve["tenor"].iloc[:2].tolist() != ["M1", "M2"]
        or curve["tenor"].duplicated().any()
        or curve["days_to_maturity"].duplicated().any()
        or not np.isfinite(curve[numeric].to_numpy(dtype=float, na_value=np.nan)).all()
        or (curve["price"] <= 0).any()
        or (curve["days_to_maturity"] < 0).any()
    ):
        raise ValueError("A curve needs unique tenors and maturities, with M1 and M2 first and positive prices.")

    near, far, back = curve["price"].iloc[[0, 1, -1]]
    days_between = curve["days_to_maturity"].iloc[1] - curve["days_to_maturity"].iloc[0]
    regime = "Flat" if isclose(back, near, rel_tol=1e-8) else (
        "Contango" if back > near else "Backwardation"
    )
    return {
        "front_to_back_slope": float(back - near),
        "calendar_spread": float(near - far),
        "annualized_roll_yield": float((near / far - 1) * 365 / days_between),
        "regime": regime,
    }


def simulate_ffa_monthly_settlement(
    spot_series: pd.Series, contract_price: float, days_in_month: int = 20,
) -> pd.DataFrame:
    """Mark a long FFA per quote unit after each published spot observation.

    Supply the published fixings in order, including a prefix for a month in
    progress. The running accrued average uses those fixings. The estimated
    final settlement averages observed fixings with the latest fixing projected
    for every remaining publication day. Mark-to-market is that estimate less
    the contract price. The final row of a complete month is the arithmetic
    monthly settlement less the contract price.

    Realized volatility decay is the expanding sample standard deviation of
    daily spot changes, scaled by the remaining fraction of the month. This
    estimates the mark's sensitivity to a persistent shift in unfixed spot
    in quote units. It is zero after the last fixing and undefined before
    two spot changes are available.
    """
    if isinstance(days_in_month, bool) or not isinstance(days_in_month, Integral) or days_in_month <= 0:
        raise ValueError("days_in_month must be a positive integer.")
    spot = pd.to_numeric(spot_series).astype(float)
    if not 0 < len(spot) <= days_in_month:
        raise ValueError("Supply between one fixing and the number of publication days.")
    if not np.isfinite(spot.to_numpy()).all() or not np.isfinite(contract_price):
        raise ValueError("Spot fixings and the contract price must be finite.")
    if not spot.index.is_unique or not spot.index.is_monotonic_increasing:
        raise ValueError("Spot fixing labels must be unique and in chronological order.")

    fixed_days = np.arange(1, len(spot) + 1)
    remaining_weight = (days_in_month - fixed_days) / days_in_month
    fixing_sum = spot.cumsum()
    estimated_settlement = fixing_sum / days_in_month + remaining_weight * spot
    spot_vol = spot.diff().expanding(min_periods=2).std()
    volatility_decay = (spot_vol * remaining_weight).mask(remaining_weight == 0, 0.0)
    return pd.DataFrame({
        "spot": spot,
        "accrued_average": fixing_sum / fixed_days,
        "remaining_exposure_weight": remaining_weight,
        "estimated_settlement": estimated_settlement,
        "mark_to_market": estimated_settlement - contract_price,
        "realized_volatility_decay": volatility_decay,
    })


def sample_dry_bulk_curves() -> dict[str, pd.DataFrame]:
    """Independent illustrative curves in USD/day for Capesize and Panamax."""
    tenors = ["M1", "M2", "M3", "Q1", "Q2", "Cal"]
    days = [30, 61, 91, 182, 273, 638]
    return {
        fleet: pd.DataFrame({"tenor": tenors, "price": prices, "days_to_maturity": days})
        for fleet, prices in {
            "C5TC": [24_750, 23_400, 22_900, 22_450, 21_800, 21_250],
            "P5TC": [12_150, 12_500, 12_850, 13_300, 13_600, 13_250],
        }.items()
    }
