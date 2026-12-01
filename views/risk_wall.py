from common.presentation import page_header
import json

import numpy as np
import plotly.express as px
import streamlit as st

from common.portfolio import drawdowns
from common.portfolio_ui import format_value, headline_metrics, load_portfolio, model_methodology
from common.sidebar import portfolio_filters
from common.research_ui import render_drawdown_episodes

page_header('Risk Wall',
            'Understand the losses behind the return, and what another shock could mean.', 'Equities / Risk')
symbols, start, end, *_ = portfolio_filters()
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

losses, volatility, correlation = st.tabs(["Drawdowns & stress", "Volatility", "Correlations"])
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
