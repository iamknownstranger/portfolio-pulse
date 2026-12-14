from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common.data import get_price_data
from common.freight_curve import (
    curve_metrics,
    sample_dry_bulk_curves,
    simulate_ffa_monthly_settlement,
)
from common.presentation import page_header

COMMODITY_TICKERS = {
    "GC=F": "Gold",
    "SI=F": "Silver",
    "HG=F": "Copper",
    "CL=F": "WTI Crude",
    "BZ=F": "Brent Crude",
    "NG=F": "Natural Gas",
    "ZC=F": "Corn",
    "ZW=F": "Wheat",
}
FREIGHT_TICKERS = {
    "BDRY": "Breakwave Dry Bulk Shipping ETF",
    "SBLK": "Star Bulk Carriers",
    "GNK": "Genco Shipping & Trading",
    "GOGL": "Golden Ocean Group (historical)",
    "ZS=F": "Soybeans",
}
PRESETS = {
    "Commodities": COMMODITY_TICKERS,
    "Dry Bulk & Agri Freight": {
        **FREIGHT_TICKERS,
        **{ticker: COMMODITY_TICKERS[ticker] for ticker in ("ZC=F", "ZW=F")},
    },
}


def render_markets():
    preset = st.selectbox("Market group", list(PRESETS))
    universe = PRESETS[preset]
    col_from, col_to, col_sel = st.columns([1, 1, 2])
    start_date = col_from.date_input("Start date", value=date.today() - timedelta(days=365))
    end_date = col_to.date_input("End date", value=date.today())
    tickers = col_sel.multiselect(
        "Instruments", list(universe), default=list(universe), format_func=universe.__getitem__,
        key=f"commodities_{preset}",
    )
    if not tickers:
        st.info("Select at least one instrument to analyze.")
        return
    if end_date < start_date:
        st.warning("Choose an end date on or after the start date.")
        return

    prices = get_price_data(tickers, start_date.isoformat(), end_date.isoformat())
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all").dropna(how="all")
    if prices.empty:
        st.warning("No price data are available for the selected instruments and dates.")
        return

    missing = [ticker for ticker in tickers if ticker not in prices]
    if missing:
        st.caption(f"No prices in this period for {', '.join(missing)}.")
    prices = prices.rename(columns=universe)
    returns = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna(how="all")

    st.subheader("Snapshot")
    cols = st.columns(min(4, len(prices.columns)))
    first_prices = {}
    for i, name in enumerate(prices.columns):
        valid = prices[name].dropna()
        first, latest = valid.iloc[[0, -1]]
        first_prices[name] = first
        period_return = f"{(latest / first - 1):+.2%} over available dates" if first else None
        cols[i % len(cols)].metric(name, f"{latest:,.2f}", period_return)

    st.subheader("Relative Performance")
    basis = pd.Series(first_prices).replace(0, np.nan)
    normalized = prices / basis * 100
    perf_fig = px.line(normalized, x=normalized.index, y=normalized.columns,
                       labels={"x": "Date", "value": "Indexed (first close = 100)"})
    st.plotly_chart(perf_fig, width="stretch")

    st.subheader("30-Day Rolling Volatility (annualized)")
    rolling_vol = returns.rolling(30).std() * np.sqrt(252) * 100
    vol_fig = px.line(rolling_vol, x=rolling_vol.index, y=rolling_vol.columns,
                      labels={"x": "Date", "value": "Volatility (%)"})
    st.plotly_chart(vol_fig, width="stretch")

    if len(prices.columns) > 1:
        st.subheader("Return Correlations")
        corr_fig = px.imshow(returns.corr(method="pearson"), text_auto=".2f",
                             title="Daily Return Correlation Matrix")
        st.plotly_chart(corr_fig, width="stretch")


def render_freight_curve():
    curves = sample_dry_bulk_curves()
    fleets = {"C5TC": "Capesize (C5TC)", "P5TC": "Panamax (P5TC)"}
    fleet = st.selectbox("Sample freight curve", list(curves), format_func=fleets.__getitem__)
    curve = curves[fleet]
    metrics = curve_metrics(curve)

    st.caption("Illustrative forward quotes in USD per day.")
    columns = st.columns(4)
    columns[0].metric("Curve regime", metrics["regime"])
    columns[1].metric("Front-to-back slope", f"${metrics['front_to_back_slope']:+,.0f}")
    columns[2].metric("M1 less M2", f"${metrics['calendar_spread']:+,.0f}")
    columns[3].metric("M1 → M2 annualized roll yield", f"{metrics['annualized_roll_yield']:+.2%}")
    fig = px.line(curve, x="days_to_maturity", y="price", markers=True,
                  labels={"days_to_maturity": "Days to maturity", "price": "Forward rate (USD/day)"},
                  hover_data={"tenor": True})
    fig.update_xaxes(tickvals=curve["days_to_maturity"], ticktext=curve["tenor"])
    st.plotly_chart(fig, width="stretch")

    st.subheader("FFA Monthly Average Settlement")
    st.caption("A long FFA settles against the arithmetic mean of the month's published spot fixings. "
               "The projected settlement carries the most recent spot forward over the unpublished days.")
    col_rate, col_days, col_shock = st.columns(3)
    front_price = float(curve.loc[curve["tenor"] == "M1", "price"].iloc[0])
    contract_price = col_rate.number_input(
        "Contract rate (USD/day)", min_value=0.0, value=front_price, step=100.0,
        key=f"ffa_contract_price_{fleet}",
    )
    days = col_days.slider("Publication days in month", 15, 24, 20)
    shock_pct = col_shock.slider("Persistent spot shock (%)", -50, 50, 20) / 100
    early, late = days // 5 + 1, days - days // 5
    fixing_days = pd.RangeIndex(1, days + 1, name="Fixing day")
    baseline = pd.Series(front_price * (1 + 0.025 * np.sin(np.arange(days) / 1.8)), index=fixing_days)
    cases = {
        "Baseline": baseline,
        f"Shock from fixing {early}": baseline * np.where(fixing_days >= early, 1 + shock_pct, 1),
        f"Shock from fixing {late}": baseline * np.where(fixing_days >= late, 1 + shock_pct, 1),
    }
    scenarios = {
        label: simulate_ffa_monthly_settlement(spot, contract_price, days)
        for label, spot in cases.items()
    }
    columns = st.columns(len(scenarios))
    final_baseline = scenarios["Baseline"]["mark_to_market"].iloc[-1]
    for col, (label, path) in zip(columns, scenarios.items()):
        final_pnl = path["mark_to_market"].iloc[-1]
        delta = f"${final_pnl - final_baseline:+,.2f} vs baseline" if label != "Baseline" else None
        col.metric(f"{label} final P&L", f"${final_pnl:,.2f}", delta)

    marks = pd.DataFrame({label: path["mark_to_market"] for label, path in scenarios.items()})
    fig = px.line(marks, x=marks.index, y=marks.columns,
                  labels={"value": "Long FFA mark-to-market (USD/day)", "variable": "Scenario"},
                  title="Mark-to-market through the settlement month")
    fig.add_hline(y=0, line_dash="dot")
    st.plotly_chart(fig, width="stretch")

    scenario = st.selectbox("Inspect daily fixings", list(scenarios))
    path = scenarios[scenario].rename(columns={
        "spot": "Spot fixing",
        "accrued_average": "Accrued average",
        "remaining_exposure_weight": "Remaining exposure",
        "estimated_settlement": "Estimated settlement",
        "mark_to_market": "Mark-to-market",
        "realized_volatility_decay": "Exposure-weighted spot volatility",
    })
    st.caption("Exposure-weighted volatility scales the realized standard deviation of daily spot changes by the remaining "
               "exposure. Rates and P&L are shown in USD per day of contract quantity.")
    st.dataframe(path, width="stretch", column_config={
        name: st.column_config.NumberColumn(format="%.2f" if name != "Remaining exposure" else "percent")
        for name in path.columns
    })


page_header("Commodities", "Front-month futures, freight proxies and dry bulk settlement analytics.",
            "Markets / Commodities")
markets, freight = st.tabs(["Market performance", "Freight & Futures Curve"], on_change="rerun",
                           key="commodities_tab")
if markets.open:
    with markets:
        render_markets()
if freight.open:
    with freight:
        render_freight_curve()
