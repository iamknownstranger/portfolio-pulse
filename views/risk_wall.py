import csv
import json
from decimal import Decimal
from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common.clearing_recon import (
    BROKER_REQUIRED, INTERNAL_REQUIRED, reconcile_clearing_statement, sample_clearing_datasets,
    sample_clearing_replay,
)
from common.portfolio import drawdowns
from common.portfolio_ui import format_value, headline_metrics, load_portfolio, model_methodology
from common.presentation import page_header
from common.research_ui import render_drawdown_episodes
from common.sidebar import portfolio_filters


def read_clearing_csv(upload):
    data = StringIO(upload.getvalue().decode("utf-8-sig"), newline="")
    rows = (row for row in csv.reader(data, strict=True) if row)
    columns = next(rows, None)
    if not columns:
        raise ValueError(f"{upload.name} needs a CSV header.")
    columns = [name.strip().lower() for name in columns]
    records = []
    for line_number, row in enumerate(rows, 2):
        if len(row) != len(columns):
            raise ValueError(f"{upload.name} record {line_number} must have {len(columns)} fields.")
        records.append(row)
    return pd.DataFrame(records, columns=columns, dtype=object)


def format_usd(value):
    if value is None:
        return "—"
    prefix = "-$" if value < 0 else "$"
    return f"{prefix}{value.copy_abs():,.2f}"


def clearing_row_color(value):
    if value == "MATCHED":
        return "background-color: #184C3E; color: #DAF8E8"
    if value:
        return "background-color: #632A39; color: #FFE9EE"
    return ""


def render_clearing_recon():
    source = st.radio(
        "Statement source", ["FFA sample with breaks", "Clean FFA sample", "Upload CSVs"],
        horizontal=True, key="clearing_source",
    )
    if source == "Upload CSVs":
        with st.expander("CSV columns and conventions"):
            st.markdown(f"**Internal positions** · `{', '.join(INTERNAL_REQUIRED)}`")
            st.markdown(f"**Broker statement** · `{', '.join(BROKER_REQUIRED)}`")
            st.write(
                "Use a single clearing account, business date and currency (USD), with one row per "
                "contract, tenor and exchange. Each file needs a UTF-8 header. Use negative lots for shorts "
                "and positive fees for charges."
            )
            st.write(
                "In the internal file, use `previous_settle_price` for carried lots. Leave it blank to use "
                "`avg_entry_price` on new lots. For intraday trades, provide `opening_lots` and `trade_cost`, "
                "the sum of signed trade lots × multiplier × fill price in USD. Provide internal `fees` "
                "when the desk has an estimate."
            )
            st.write(
                "In the broker file, `initial_margin` is posted margin and `collateral` is the broker's "
                "post-VM, post-fee collateral allocation. Supply both on every line to see their respective "
                "portfolio totals."
            )
        left, right = st.columns(2)
        internal_upload = left.file_uploader("Internal positions CSV", type="csv", key="internal_clearing_csv")
        broker_upload = right.file_uploader("Broker statement CSV", type="csv", key="broker_clearing_csv")
        if internal_upload is None or broker_upload is None:
            return
    try:
        if source == "Upload CSVs":
            internal = read_clearing_csv(internal_upload)
            broker = read_clearing_csv(broker_upload)
        else:
            internal, broker = sample_clearing_datasets(with_breaks=source == "FFA sample with breaks")
        result = reconcile_clearing_statement(internal, broker)
    except (ValueError, csv.Error) as exc:
        st.error(f"Unable to reconcile the statements. {exc}")
        return

    total = result.totals
    st.caption(
        "USD. Cash variance is broker minus desk for variation margin less fees. "
        "The open break count counts affected contracts. Margin utilization uses required initial margin divided "
        "by reported collateral."
    )
    kpis = [
        ("Daily Variation Margin P&L", format_usd(total.internal_variation_margin)),
        ("Initial Margin Posted", format_usd(total.initial_margin_posted)),
        ("Margin Utilization %", "—" if total.margin_utilization is None else f"{total.margin_utilization:.2%}"),
        ("Open Breaks Count", f"{total.open_break_count:,}"),
        ("Total Cash Variance", format_usd(total.cash_variance)),
    ]
    for column, (label, value) in zip(st.columns(len(kpis)), kpis, strict=True):
        column.metric(label, value)
    balance = [
        ("Margin required", total.initial_margin_required), ("Collateral", total.collateral),
        ("Margin excess / deficit", total.margin_excess), ("Desk net exposure", total.net_exposure),
        ("Gross cash variance", total.gross_cash_variance),
    ]
    st.caption(" · ".join(f"{label} {format_usd(value)}" for label, value in balance))
    display = result.lines.map(lambda value: str(value) if isinstance(value, (Decimal, int)) else value)
    st.dataframe(
        display.style.map(clearing_row_color, subset=["status", "breaks"]),
        column_config={name: name.replace("_", " ").capitalize() for name in display.columns},
        hide_index=True, width="stretch",
    )
    st.download_button("Download daily reconciliation CSV", result.to_csv(), "clearing-reconciliation.csv",
                       mime="text/csv", on_click="ignore")
    if source != "Upload CSVs":
        with st.expander("Replay the sample close"):
            before, finalized = sample_clearing_replay()
            st.caption("The event-time replay starts from the desk book, applies the intraday fill and "
                       "restates the close when the last S10TC settlement quote arrives late.")
            st.dataframe({
                "Closing P&L (USD)": ["Before late quote", "Finalized replay", "Desk variation margin", "Replay variance"],
                "Amount": list(map(format_usd, [before, finalized, total.internal_variation_margin,
                                               finalized - total.internal_variation_margin])),
            }, hide_index=True, width="stretch")


page_header('Risk Wall',
            'Understand the losses behind the return, and what another shock could mean.', 'Equities / Risk')
overview = st.container()
losses, volatility, correlation, clearing = st.tabs(
    ["Drawdowns & stress", "Volatility", "Correlations", "Clearing & margin recon"],
    key="risk_wall_tab", on_change="rerun",
)
if clearing.open:
    with clearing:
        render_clearing_recon()
    st.stop()

symbols, start, end, *_ = portfolio_filters()
with overview:
    portfolio = load_portfolio(symbols, start, end)
    stats = headline_metrics(portfolio)
    st.subheader("One-day loss estimates")
    st.caption("All three estimates below use a 95% confidence level and a one-observation horizon. Historical losses can exceed them.")
    cols = st.columns(3)
    for col, label, key, help_text in [
        (cols[0], "Historical VaR · 95%", "var_95", "5th percentile of observed returns, expressed as a non-negative loss."),
        (cols[1], "Expected shortfall · 95%", "cvar_95", "Average loss in the worst 5% of observations."),
        (cols[2], "EWMA VaR · 95%", "ewma_var_95", "Normal approximation with daily EWMA second moment, decay 0.94; no annualization."),
    ]:
        col.metric(label, format_value(stats[key], True), help=help_text)

with losses:
    dd = drawdowns(portfolio.wealth) * 100
    fig = px.area(x=dd.index, y=dd, labels={"x": "Date", "y": "Drawdown (%)"},
                  title="Distance from the running peak", color_discrete_sequence=["#F58C93"])
    st.plotly_chart(fig, width="stretch")
    render_drawdown_episodes(portfolio.wealth, "risk")
    st.subheader("Stress your model value")
    value = st.number_input("Illustrative portfolio value ($)", min_value=1.0, value=10000.0, step=1000.0)
    cols = st.columns(3)
    peak_ratio = portfolio.wealth.max() / portfolio.wealth.iloc[-1]
    for col, shock in zip(cols, [-0.05, -0.10, -0.20]):
        with col.container(border=True):
            st.metric(f"{shock:.0%} shock", format_value(value * (1 + shock), dollars=True),
                      format_value(value * shock, dollars=True))
            st.caption(f"Resulting drawdown from historical peak: {(1 + shock) / peak_ratio - 1:.2%}")
    st.caption("Illustrative simultaneous shocks to portfolio value. These are scenarios, not probability estimates.")
with volatility:
    window = st.select_slider("Rolling window (observations)", [10, 21, 63], value=21)
    rolling = portfolio.returns.rolling(window).std() * np.sqrt(252) * 100
    if rolling.dropna().empty:
        st.info(f"At least {window} return observations are needed for this chart.")
    else:
        fig = px.line(x=rolling.index, y=rolling, labels={"x": "Date", "y": "Annual volatility (%)"})
        st.plotly_chart(fig, width="stretch")
    fig = px.histogram(x=portfolio.returns * 100, nbins=45, labels={"x": "Portfolio return (%)"},
                       title="Observed return distribution")
    st.plotly_chart(fig, width="stretch")
with correlation:
    st.caption("Correlations are calculated from returns rather than price levels.")
    fig = px.imshow(portfolio.asset_returns.corr(), zmin=-1, zmax=1, text_auto=".2f",
                    color_continuous_scale="RdBu_r", aspect="auto")
    st.plotly_chart(fig, width="stretch")
with st.expander("AI Macro Stress Scenario"):
    from common.ai_schemas import StressScenarioSpec
    from common.llm_client import OpenAICompatibleClient
    from common.stress import apply_macro_stress

    st.caption("Describe a scenario or enter its assumptions below. Review the calculated impact before applying it.")
    saved = st.session_state.get("stress_scenario", {})
    provider = st.session_state.get("_ai_live_settings")
    preset_text = "Apply a 15% loss to all holdings, increase volatility to 1.5 times, and shift correlations 0.25 toward one."
    request = st.text_input(
        "Describe a scenario", value=preset_text, max_chars=1500,
        help="The example works offline. For free-form prompts, connect a live provider in AI Research Copilot.",
    )
    if st.button("Preview described scenario"):
        try:
            scenario = None
            if request.strip().casefold() == preset_text.casefold():
                scenario = StressScenarioSpec(
                    name="Broad market stress", description=request.strip(),
                    default_shock=-0.15, correlation_shift=0.25, volatility_multiplier=1.5,
                )
            elif request.strip() and provider:
                with st.spinner("Drafting scenario assumptions…"):
                    client = OpenAICompatibleClient(provider["api_key"], provider["model"], provider["base_url"])
                    scenario = client.generate_structured(
                        json.dumps({"request": request, "tickers": symbols}), StressScenarioSpec,
                        system_prompt=(
                            "Translate the request to a stress scenario for the supplied tickers. "
                            "Use fractional asset returns and a correlation shift toward one. "
                            "Use neutral values for unspecified assumptions and describe them. "
                            "Only draft inputs. Do not calculate or predict portfolio outcomes."
                        ),
                    )
            else:
                st.info("Use the example, enter assumptions below, or connect a live provider in the Copilot.")
            if scenario is not None:
                output = apply_macro_stress(portfolio.prices, portfolio.weights, scenario)
                st.session_state["_stress_preview"] = {
                    "scenario": scenario.model_dump(), "output": output, "symbols": tuple(symbols),
                    "start": start, "end": end, "weights": portfolio.weights.to_dict(),
                }
        except (ValueError, TypeError, TimeoutError, RuntimeError) as exc:
            st.error(f"Scenario preview unavailable. {exc}")
    with st.form("stress_scenario_form"):
        name = st.text_input("Scenario name", value=saved.get("name", "Rate spike"))
        description = st.text_input("Scenario description", value=saved.get("description", "Broad market shock with higher volatility"))
        shock = st.number_input("Default asset shock (%)", min_value=-100.0, max_value=1000.0, value=float(saved.get("default_shock", -0.15)) * 100)
        asset_shocks = st.text_area("Asset-specific shocks (JSON fractions)", value=json.dumps(saved.get("asset_shocks", {})))
        correlation = st.slider("Correlation shift toward one", 0.0, 1.0, float(saved.get("correlation_shift", 0.25)), 0.05)
        multiplier = st.number_input("Volatility multiplier", min_value=0.0, max_value=10.0, value=float(saved.get("volatility_multiplier", 1.5)), step=0.1)
        preview = st.form_submit_button("Preview scenario")
    if preview:
        try:
            scenario = StressScenarioSpec(name=name, description=description, asset_shocks=json.loads(asset_shocks), default_shock=shock / 100,
                                          correlation_shift=correlation, volatility_multiplier=multiplier)
            output = apply_macro_stress(portfolio.prices, portfolio.weights, scenario)
            st.session_state["_stress_preview"] = {"scenario": scenario.model_dump(), "output": output,
                                                   "symbols": tuple(symbols), "start": start, "end": end, "weights": portfolio.weights.to_dict()}
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
    pending = st.session_state.get("_stress_preview")
    if pending and (pending["symbols"], pending["start"], pending["end"]) == (tuple(symbols), start, end) and pending.get("weights") == portfolio.weights.to_dict():
        st.json({"old": saved, "new": pending["scenario"]})
        output = pending["output"]
        st.metric("Immediate scenario return", format_value(output["immediate_shock_return"], True))
        st.dataframe({"Before": output["before"], "After": output["after"]}, width="stretch")
        if st.button("Apply scenario to session"):
            st.session_state["stress_scenario"] = pending["scenario"]
            st.success("Scenario applied to this session.")
        with st.expander("Methodology and risk contributions"):
            st.write(output["methodology"])
            st.json(output["risk_contributions"])

model_methodology()
