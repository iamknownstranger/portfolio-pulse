"""In-process, session-scoped AI research workspace."""
from dataclasses import asdict
import math
import os
from urllib.parse import urlsplit

import pandas as pd
import plotly.express as px
import streamlit as st

from common.ai_cache import AICache
from common.ai_schemas import StressScenarioSpec
from common.backtesting import BacktestConfig
from common.demo_traces import DEMO_SCENARIOS, get_demo_response
from common.agent import PortfolioCopilotAgent
from common.llm_client import (OpenAICompatibleClient, GeminiClient,
                               DEFAULT_OPENAI_MODEL, DEFAULT_GEMINI_MODEL)
from common.presentation import page_header
from common.sidebar import portfolio_filters
from common.tools import get_tool_registry

page_header("AI Research Copilot", "Explore grounded research, inspect the evidence, and review changes before applying them.", "AI Research")
symbols, start, end, _, benchmark, _ = portfolio_filters()
current_weights = st.session_state.get("portfolio_weights") or {symbol: 1 / len(symbols) for symbol in symbols}
response_scope = (tuple(symbols), start, end, tuple(sorted(current_weights.items())))
live_settings = st.session_state.get("_ai_live_settings", {})
mode = st.radio("Research mode", ["Cached demo", "Live BYOK"],
                index=int(bool(live_settings)), horizontal=True)
st.caption("Demo examples are recorded illustrations and may use a different portfolio from your current holdings.")
client = None
if mode == "Live BYOK":
    providers = ["OpenAI", "Gemini", "Groq", "OpenRouter"]
    configured_url = os.getenv("PORTFOLIO_PULSE_COMPATIBLE_BASE_URL")
    if configured_url:
        providers.append("Admin-configured compatible endpoint")
    previous_provider = live_settings.get("provider")
    provider = st.selectbox("Provider", providers,
                            index=providers.index(previous_provider) if previous_provider in providers else 0)
    matching_provider = provider == previous_provider
    key = st.text_input(
        "API key", type="password", key=f"_ai_api_key_{provider}",
        value=live_settings.get("api_key", "") if matching_provider else "",
        help="Kept in this Streamlit session only.",
    )
    defaults = {"OpenAI": DEFAULT_OPENAI_MODEL, "Gemini": DEFAULT_GEMINI_MODEL,
                "Groq": "openai/gpt-oss-120b", "OpenRouter": "openai/gpt-5.4-mini",
                "Admin-configured compatible endpoint": DEFAULT_OPENAI_MODEL}
    model = st.text_input("Model", value=live_settings["model"] if matching_provider else defaults[provider],
                          key=f"_ai_model_{provider}").strip()
    if key.strip() and model:
        urls = {"Groq": "https://api.groq.com/openai/v1", "OpenRouter": "https://openrouter.ai/api/v1",
                "Admin-configured compatible endpoint": configured_url}
        try:
            if provider == "Gemini":
                client = GeminiClient(key, model)
            else:
                client = OpenAICompatibleClient(
                    key, model, **({"base_url": urls[provider]} if provider in urls else {}),
                )
            st.session_state["_ai_live_settings"] = {
                "provider": provider, "model": model, "base_url": client.base_url, "api_key": key,
            }
        except (RuntimeError, ValueError):
            st.error("Provider setup failed. Check the selected model and endpoint.")
if client is None:
    st.session_state.pop("_ai_live_settings", None)

st.subheader("Explore a workflow")
cols = st.columns(5)
for col, scenario in zip(cols, DEMO_SCENARIOS):
    if col.button(scenario.title, key=f"demo_{scenario.id}", width="stretch"):
        st.session_state["_ai_response"] = get_demo_response(scenario.id)
        st.session_state["_ai_question"] = scenario.prompt
        st.session_state["_ai_response_scope"] = response_scope
question = st.text_area("Ask a research question", key="_ai_question", placeholder="Ask about portfolio risk, filings, market data, or a backtest.")
if st.button("Ask copilot", type="primary", disabled=mode != "Live BYOK" or client is None):
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        active = st.session_state.get("backtest_active")
        try:
            run_id = active["manifest"]["run_id"] if active else ""
            if "_ai_cache" not in st.session_state:
                st.session_state["_ai_cache"] = AICache(max_entries=256)
            cache = st.session_state["_ai_cache"]
            frames = {}
            if active:
                frames["v_trade_ledger"] = active["result"].ledger
                prices = active["prices"].drop(columns="__benchmark__", errors="ignore")
                frames["v_price_history"] = (
                    prices.rename_axis(index="date", columns="symbol").stack()
                    .rename("close").reset_index()
                )
            registry = get_tool_registry(llm_client=client, cache=cache, session_frames=frames)
            with st.spinner("Researching with governed tools…"):
                response = PortfolioCopilotAgent(client, registry, cache, cache_scope=run_id).run(
                    question,
                    context={"tickers": symbols, "start_date": start, "end_date": end,
                             "benchmark": benchmark, "weights": current_weights},
                )
            st.session_state["_ai_response"] = response
            st.session_state["_ai_response_scope"] = response_scope
        except Exception as exc:
            st.error(f"Research could not be completed: {exc}")

active = st.session_state.get("backtest_active")
if active:
    st.caption("SQL includes the active backtest’s execution ledger and adjusted price history.")
response = st.session_state.get("_ai_response")
if response:
    st.divider()
    st.markdown(response.answer_markdown)
    for citation_index, citation in enumerate(response.citations):
        st.markdown(f"**{citation.label}**" + (f" · {citation.filing_date}" if citation.filing_date else ""))
        if citation.url and urlsplit(citation.url).netloc == "www.sec.gov" and citation.url.startswith("https://"):
            st.link_button("Open source", citation.url, key=f"citation_{citation_index}")
        st.text(citation.excerpt)
    for index, result in enumerate(response.sql_results):
        frame = pd.DataFrame(result.rows, columns=result.columns)
        spec = result.chart_spec
        if spec and spec.chart_type != "table" and spec.y and all(x in frame.columns for x in spec.y) and (not spec.x or spec.x in frame.columns) and (not spec.color or spec.color in frame.columns):
            try:
                fig = getattr(px, spec.chart_type)(frame, x=spec.x, y=spec.y, color=spec.color, title=spec.title)
                st.plotly_chart(fig, width="stretch", key=f"ai_chart_{index}")
            except (ValueError, TypeError):
                st.dataframe(frame, width="stretch")
        else:
            st.dataframe(frame, width="stretch")
        with st.expander(f"Auditable SQL {index + 1}"):
            st.code(result.sql, language="sql")
            st.caption(f"{result.row_count} rows" + (" · truncated" if result.truncated else ""))
            for attempt in result.repair_attempts:
                st.json(attempt.model_dump())
    with st.expander("Execution, repair & telemetry"):
        st.caption(f"{response.mode.title()} · {response.total_tokens:,} tokens · {response.total_latency_ms:.0f} ms · " + ("$0 demo" if response.mode == "demo" else f"estimated ${response.estimated_cost_usd:.6f}" if response.cost_is_estimated else "cost unavailable"))
        cache = st.session_state.get("_ai_cache")
        if cache:
            st.caption(f"Session cache: {cache.hits} hits · {cache.misses} misses")
        for trace in response.tool_traces:
            st.json(trace.model_dump())
        if response.numeric_grounding:
            st.write("Numeric grounding")
            st.json(response.numeric_grounding)
    for i, mutation in enumerate(response.proposed_mutations):
        with st.container(border=True):
            st.markdown(f"**Proposed change: {mutation.summary}**")
            try:
                if st.session_state.get("_ai_response_scope") != response_scope:
                    raise ValueError("Portfolio or dates changed since this response; run the research again.")
                if mutation.mutation_type == "weights":
                    weights = mutation.payload["weights"]
                    if set(weights) != set(symbols) or any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0 for v in weights.values()) or abs(sum(weights.values()) - 1) > 1e-6:
                        raise ValueError("Weights must cover exactly the current holdings, be nonnegative, and sum to one.")
                    old = st.session_state.get("portfolio_weights") or {s: 1 / len(symbols) for s in symbols}
                    new = weights
                elif mutation.mutation_type == "backtest_config":
                    old = asdict(BacktestConfig(**st.session_state.get("backtest_config", {})))
                    new = {**old, **mutation.payload}
                    config = BacktestConfig(**new)
                    config.validate()
                    if config.top_n > len(symbols):
                        raise ValueError("Momentum holdings exceed the current universe.")
                else:
                    new = StressScenarioSpec.model_validate(mutation.payload).model_dump()
                    if set(new["asset_shocks"]) - set(symbols) or any(not -1 <= x <= 10 for x in [new["default_shock"], *new["asset_shocks"].values()]) or not 0 <= new["correlation_shift"] <= 1 or not 0 <= new["volatility_multiplier"] <= 10:
                        raise ValueError("Scenario has unknown holdings or values outside supported bounds.")
                    old = st.session_state.get("stress_scenario", {})
                st.json({"old": old, "new": new})
                if st.button("Apply proposed change", key=f"apply_mutation_{i}"):
                    if mutation.mutation_type == "weights":
                        st.session_state["portfolio_weights"] = new
                        st.session_state.pop("backtest_active", None)
                    elif mutation.mutation_type == "backtest_config":
                        st.session_state["backtest_config"] = new
                        st.session_state.pop("backtest_active", None)
                        for key in ("_bt_strategy", "_bt_frequency", "_bt_lookback", "_bt_top_n"):
                            st.session_state.pop(key, None)
                    else:
                        st.session_state["stress_scenario"] = new
                    st.success("Change applied to this session.")
            except (KeyError, TypeError, ValueError) as exc:
                st.warning(f"Cannot apply this proposal: {exc}")
