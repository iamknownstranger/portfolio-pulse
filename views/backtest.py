"""Backtesting workspace for daily equity and derivatives-proxy strategies and model allocations."""

from dataclasses import asdict, replace
import hashlib
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from common.data import get_benchmark_data, get_ohlcv_data
from common.backtesting import (BacktestConfig, FREQUENCIES, LONG_SHORT, STRATEGIES, parameter_sensitivity_grid,
                                run_backtest, run_manifest, split_is_oos)
from common.portfolio import compare_with_benchmark, drawdowns, normalized_weights
from common.price_history import clean_prices, normalize_observation_dates
from common.portfolio_ui import format_value, growth_chart, load_portfolio
from common.presentation import page_header
from common.research_ui import render_drawdown_episodes, render_signal_research, render_validation
from common.sidebar import portfolio_filters, portfolio_settings

DRY_BULK_PRESET = "Dry Bulk & Commodities (30 to 60d)"
DRY_BULK_SYMBOLS = ["BDRY", "HG=F", "ZC=F", "ZW=F", "ZS=F", "BZ=F"]
# Futures volume counts contracts. Convert USD or US-cent quotes to USD traded value.
FUTURES_VOLUME_SCALE = {"HG=F": 25_000, "ZC=F": 50, "ZW=F": 50, "ZS=F": 50, "BZ=F": 1_000}


def set_dry_bulk_defaults():
    if st.session_state["_bt_universe"] == DRY_BULK_PRESET:
        st.session_state["backtest_config"] = {
            **st.session_state.get("backtest_config", {}), "strategy": LONG_SHORT, "lookback": 45,
        }
        st.session_state["_bt_strategy"] = LONG_SHORT
        st.session_state["_bt_lookback"] = 45
        st.session_state.pop("backtest_active", None)


page_header("Backtest", "Turn an allocation or a trading rule into evidence. Compare the outcome, inspect the costs, and test its stability.",
            "Strategy research")
symbols, start, end, _, benchmark_symbol, benchmark_name = portfolio_filters()
requested = st.session_state.pop("backtest_requested_source", None)
if requested == "Optimizer target":
    st.session_state["_bt_universe"] = "Portfolio tickers"
universe = st.radio("Backtest universe", ["Portfolio tickers", DRY_BULK_PRESET], horizontal=True,
                    key="_bt_universe", on_change=set_dry_bulk_defaults)
preset = universe == DRY_BULK_PRESET
if preset:
    symbols = DRY_BULK_SYMBOLS
    st.caption("Equal-weight proxy sleeves · " + ", ".join(symbols))
portfolio = load_portfolio(symbols, start, end)
rf = portfolio_settings()["risk_free_rate"]

with st.container(border=True):
    st.markdown("**01  Build a hypothesis  →  02  Run the simulation  →  03  Inspect the evidence**")
    st.caption("Daily adjusted closes · Fractional model units · Signals execute at the next common close")

candidate = st.session_state.get("backtest_candidate")
valid_candidate = not preset and candidate and set(candidate["weights"]) == set(symbols)
sources = [DRY_BULK_PRESET if preset else "Current model"] + (["Optimizer target"] if valid_candidate else [])
if requested in sources:
    st.session_state["backtest_source"] = requested
if st.session_state.get("backtest_source") not in sources:
    st.session_state["backtest_source"] = sources[0]
if requested in sources or st.session_state.get("_bt_source") not in sources:
    st.session_state["_bt_source"] = st.session_state["backtest_source"]
source = st.selectbox("Allocation source", sources, key="_bt_source")
st.session_state["backtest_source"] = source
weights = (pd.Series(candidate["weights"]).reindex(symbols) if source == "Optimizer target"
           else normalized_weights(symbols) if preset else portfolio.weights)
if source == "Optimizer target":
    st.info(f"Testing the copied {candidate['label']} target, estimated over "
            f"{candidate.get('estimated_start', 'its source start')} – {candidate.get('estimated_end', 'its source end')}. "
            "Backtest observations inside that estimation window are in-sample. A later-window split does not remove that overlap.")

with st.expander("Strategy & execution settings", expanded=False):
    defaults = BacktestConfig(**st.session_state.get("backtest_config", {}))
    with st.form("backtest_form", enter_to_submit=False):
        cols = st.columns(3)
        strategy = cols[0].selectbox("Strategy template", STRATEGIES, key="_bt_strategy",
                                     index=0 if "_bt_strategy" in st.session_state else STRATEGIES.index(defaults.strategy))
        frequency = cols[1].selectbox("Rebalance decisions", FREQUENCIES, index=FREQUENCIES.index(defaults.frequency), key="_bt_frequency")
        capital = cols[2].number_input("Starting capital ($)", min_value=1.0, max_value=1e12, value=defaults.initial_capital, step=1000.0)
        cols = st.columns(3)
        lookback = cols[0].number_input("Strategy lookback (observations)", min_value=2, max_value=504,
                                       value=None if "_bt_lookback" in st.session_state else defaults.lookback, key="_bt_lookback")
        top_n = cols[1].number_input("Momentum holdings", min_value=1, max_value=len(symbols), value=min(defaults.top_n, len(symbols)), key="_bt_top_n")
        cash_rate = cols[2].number_input("Annual cash yield (%)", min_value=0.0, max_value=100.0, value=defaults.cash_rate * 100, step=.25)
        cols = st.columns(2)
        commission = cols[0].number_input("Commission (bps per side)", min_value=0.0, max_value=1000.0, value=defaults.commission_bps, step=1.0)
        slippage = cols[1].number_input("Slippage (bps per side)", min_value=0.0, max_value=1000.0, value=defaults.slippage_bps, step=1.0)
        cols = st.columns(2)
        impact = cols[0].number_input("Impact (bps at 100% of ADV)", min_value=0.0,
                                      value=defaults.impact_bps_per_sqrt_adv, step=5.0)
        participation = cols[1].number_input("Maximum ADV participation (%)", min_value=0.0, max_value=100.0,
                                             value=defaults.max_adv_participation * 100, step=1.0,
                                             help="100% leaves participation uncapped.")
        st.caption("1 bp = 0.01% of traded notional. Buy & hold enters once. Trend filter invests each sleeve above "
                   "its trailing average. Long/Short Trend uses the sign of each sleeve's trailing return and "
                   "targets up to 1× gross. Both trend rules decide daily. Momentum rotation uses the selected schedule.")
        st.caption("Liquidity uses the previous 20 common closes’ price × volume. A participation cap needs "
                   "positive ADV to fill. Where ADV is unavailable, an uncapped order pays base slippage.")
        st.caption("Momentum uses the entire selected ticker universe, including zero-weight tickers, and invests 100% "
                   "among qualifying names. It ignores source allocation weights; when no ticker qualifies, it holds cash.")
        submitted = st.form_submit_button("Run backtest", type="primary", width="stretch")

config = BacktestConfig(strategy, frequency, int(lookback), int(top_n), capital, commission, slippage,
                        cash_rate / 100, impact, participation / 100)
prices = portfolio.prices
benchmark_prices = None
benchmark = get_benchmark_data(benchmark_symbol, start, end)
if not benchmark.empty:
    try:
        benchmark = clean_prices(benchmark.rename("Benchmark").to_frame()).iloc[:, 0]
        aligned, _, _ = compare_with_benchmark(prices, benchmark, weights)
        prices = aligned.prices
        benchmark_prices = benchmark.reindex(prices.index).to_frame("Benchmark")
    except ValueError:
        st.info("Too little overlapping benchmark history. Running the strategy without a benchmark comparison.")
else:
    st.info("Benchmark prices are unavailable. The strategy can still be tested.")

volumes = None
if config.uses_liquidity:
    with st.spinner("Loading historical volumes…"):
        volume_data = get_ohlcv_data(symbols, start, end).get("Volume", pd.DataFrame())
    volumes = normalize_observation_dates(volume_data).reindex(index=prices.index, columns=prices.columns)
    scale = pd.Series({symbol: FUTURES_VOLUME_SCALE.get(symbol, float("nan")) if symbol.endswith("=F") else 1
                       for symbol in volumes.columns})
    volumes = volumes.mul(scale, axis=1)
    missing_adv = volumes.columns[~volumes.gt(0).any()]
    if len(missing_adv):
        st.warning("Dollar ADV is unavailable for " + ", ".join(missing_adv) + ". "
                   "Possible causes include missing volume and unknown futures contract size. "
                   "These assets use base slippage when uncapped. A participation cap blocks their fills.")

context = {"requested_start": start, "requested_end": end, "source": source,
           "source_label": candidate["label"] if source == "Optimizer target" else source,
           "source_estimation_start": candidate.get("estimated_start") if source == "Optimizer target" else None,
           "source_estimation_end": candidate.get("estimated_end") if source == "Optimizer target" else None}
fingerprint_prices = prices.copy()
if benchmark_prices is not None:
    fingerprint_prices["__benchmark__"] = benchmark_prices.iloc[:, 0]
context_volume = volumes.to_csv() if volumes is not None else ""
context_id = hashlib.sha256((fingerprint_prices.to_csv() + context_volume + json.dumps(
    {"weights": weights.to_dict(), "benchmark": benchmark_symbol, "rf": rf, **context}, sort_keys=True)).encode()).hexdigest()
active = st.session_state.get("backtest_active")
if submitted or active is None or active["context_id"] != context_id:
    try:
        with st.spinner("Simulating holdings, cash and execution costs…"):
            result = run_backtest(prices, weights, config, volumes)
            gross = run_backtest(prices, weights, replace(config, commission_bps=0, slippage_bps=0,
                                                          impact_bps_per_sqrt_adv=0), volumes)
            benchmark_config = replace(config, strategy="Buy & hold", impact_bps_per_sqrt_adv=0,
                                       max_adv_participation=1)
            reference = run_backtest(benchmark_prices, config=benchmark_config) if benchmark_prices is not None else None
        manifest = run_manifest(result, fingerprint_prices, weights, benchmark_symbol if reference else None, rf,
                                context, volumes=volumes)
        active = {"context_id": context_id, "result": result, "gross": gross, "reference": reference,
                  "manifest": manifest, "prices": fingerprint_prices.copy(), "benchmark_name": benchmark_name,
                  "volumes": volumes}
        st.session_state["backtest_active"] = active
        st.session_state["backtest_config"] = asdict(config)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
result, gross, reference = active["result"], active["gross"], active["reference"]
manifest = active["manifest"]
stats = result.stats(rf)

st.subheader(f"{result.config.strategy} · run {manifest['run_id']}")
st.caption(f"{result.equity.index[0]:%d %b %Y} – {result.equity.index[-1]:%d %b %Y} · "
           f"{len(result.returns):,} return observations · {context['source_label']} · "
           f"{result.config.commission_bps + result.config.slippage_bps:g} base bps per side")
with st.container(key="headline_metrics"):
    cols = st.columns(4)
    for col, label, key, pct in zip(cols, ["Net total return", "CAGR", "Sharpe ratio", "Max drawdown"],
                                  ["total_return", "cagr", "sharpe", "max_drawdown"], [True, True, False, True]):
        col.metric(label, format_value(stats[key], pct))
gross_exposure = result.allocations.drop(columns="Cash").abs().sum(axis=1)
if result.config.strategy in {"Trend filter", "Momentum rotation", LONG_SHORT} and not gross_exposure.gt(1e-10).any():
    st.warning("No invested positions. Check the signal lookback, date range and liquidity settings.")
if len(result.returns) < 252:
    st.caption("Less than one year of observations. Annualized metrics can be unstable over short windows.")
if len(prices) < len(portfolio.prices):
    st.info(f"Benchmark alignment excluded {len(portfolio.prices) - len(prices)} additional portfolio price dates. "
            "Signals and returns use the remaining common calendar, without forward-filling.")

outcome, validation, signals, ledger, saved = st.tabs(["Results", "Validation", "Signal research", "Trade ledger", "Saved runs & exports"])
with outcome:
    curves = {"Strategy · net": result.equity / result.config.initial_capital,
              "Strategy · zero costs": gross.equity / result.config.initial_capital}
    if reference is not None:
        curves[f"{active['benchmark_name']} · buy & hold"] = reference.equity / result.config.initial_capital
    growth_chart(curves, title=f"Growth of ${result.config.initial_capital:,.0f}", initial_value=result.config.initial_capital)
    cols = st.columns(4)
    cols[0].metric("Final model value", format_value(stats["final_value"], dollars=True))
    cols[1].metric("Commissions + slippage", format_value(stats["total_cost"], dollars=True))
    cols[2].metric("Asset executions", f"{stats['executions']:,}", help="One buy or sell in one asset, not a closed round-trip trade.")
    exposure_label = "Average gross exposure" if result.config.strategy == LONG_SHORT else "Average invested allocation"
    cols[3].metric(exposure_label, format_value(stats["average_exposure"], True),
                   help="Arithmetic mean of absolute asset allocations at observed closes, including the initial cash-only close.")
    st.caption(f"Zero-cost versus net terminal-value difference: {format_value(gross.equity.iloc[-1] - result.equity.iloc[-1], dollars=True)}. "
               "This includes the compounding effect of costs; it differs from the cash fees paid.")
    if reference is not None:
        difference = (result.equity.iloc[-1] - reference.equity.iloc[-1]) / result.config.initial_capital * 100
        st.caption(f"Return difference versus benchmark: {difference:+.2f} percentage points. Benchmark decides at the first "
                   "common close and enters at the second, independently of strategy warm-up. It pays the same base "
                   "per-side rates and holds. Index benchmarks exclude reinvested dividends.")
    fig = px.area(x=result.equity.index, y=drawdowns(result.equity / result.equity.iloc[0]),
                  labels={"x": "Date", "y": "Drawdown"}, color_discrete_sequence=["#F38F9D"])
    fig.update_layout(yaxis_tickformat=".1%", height=280, title="Losses from the running peak")
    st.plotly_chart(fig, width="stretch")
    fig = (px.line(result.allocations.assign(Gross=gross_exposure), title="Signed allocations and gross exposure")
           if result.config.strategy == LONG_SHORT else px.area(result.allocations, title="Where the capital was allocated"))
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Allocation", xaxis_title=None, height=300, legend_orientation="h")
    st.plotly_chart(fig, width="stretch")
    render_drawdown_episodes(result.equity, "bt")
with validation:
    render_validation(result.equity, rf, "bt")
    st.subheader("In-sample and out-of-sample")
    lower, upper = result.equity.index[[1, -2]].date
    default_split = result.equity.index[min(len(result.equity) - 2, len(result.equity) * 7 // 10)].date()
    split_date = lower
    if lower < upper:
        split_date = st.slider("IS/OOS split date", min_value=lower, max_value=upper, value=default_split,
                               format="DD MMM YYYY", key=f"_bt_split_{manifest['run_id']}")
    baseline = result.equity.index.asof(pd.Timestamp(split_date))
    comparison = split_is_oos(result, split_date, risk_free_rate=rf)
    percent_stats = {"CAGR", "Annualized volatility", "Max drawdown", "Turnover", "Net return"}
    display = comparison.copy().astype(object)
    for metric in comparison.index:
        display.loc[metric] = [format_value(value, percent=metric in percent_stats, dollars=metric == "Total costs")
                               for value in comparison.loc[metric]]
    st.dataframe(display, width="stretch")
    st.caption(f"The {baseline:%d %b %Y} close ends IS and anchors OOS wealth. Open positions carry through the split. "
               "Turnover divides gross executed notional by average pre-trade equity in each window.")

    st.subheader("Lookback and slippage sensitivity")
    if result.config.strategy in {"Trend filter", "Momentum rotation", LONG_SHORT}:
        st.caption("Each cell applies one fixed rule across the same history and scores only the selected OOS window. "
                   "Use the grid to assess sensitivity, without selecting parameters from holdout results.")
        sensitivity_id = (manifest["run_id"], split_date)
        if st.button("Run sensitivity grid"):
            lookbacks = sorted({30, 45, 60, result.config.lookback})
            try:
                with st.spinner("Testing lookbacks and execution costs…"):
                    grid = parameter_sensitivity_grid(prices, weights, result.config, lookbacks, [5, 15, 25, 35, 50],
                                                      active.get("volumes"), split_date=split_date, risk_free_rate=rf)
                st.session_state["_bt_sensitivity"] = (sensitivity_id, grid)
            except ValueError as exc:
                st.error(str(exc))
        sensitivity = st.session_state.get("_bt_sensitivity")
        if sensitivity and sensitivity[0] == sensitivity_id:
            grid = sensitivity[1]
            fig = px.imshow(grid["Sharpe"], text_auto=".2f", aspect="auto", origin="lower",
                            color_continuous_scale="RdBu", color_continuous_midpoint=0,
                            labels={"color": "OOS Sharpe"})
            fig.update_traces(customdata=grid["Net return"].to_numpy(),
                              hovertemplate="Lookback: %{y}<br>Slippage: %{x} bps<br>Sharpe: %{z:.2f}"
                                            "<br>Net return: %{customdata:.2%}<extra></extra>")
            fig.update_layout(xaxis_type="category", yaxis_type="category")
            st.plotly_chart(fig, width="stretch")
    else:
        st.caption("Trend filter, Momentum rotation and Long/Short Trend use a lookback.")
    if source == "Optimizer target":
        st.info("The recipe records the optimizer's source window. Any overlap with it remains in-sample; "
                "a chronological return split does not remove that overlap. Rebalancing's Forward validation re-estimates each fold on earlier data.")
with signals:
    render_signal_research(prices, "bt_signal")
with ledger:
    st.subheader("Every execution, with its decision timestamp")
    st.caption("Signed units are positive for buys and negative for sells. Reference prices are adjusted closes. "
               "Slippage is booked as a separate cash cost. Units are synthetic, not actual broker share counts. "
               "Open positions remain marked at the end; there is no automatic final sale.")
    if result.ledger.empty:
        st.info("No asset executions for these rules and dates.")
    else:
        st.dataframe(result.ledger, hide_index=True, width="stretch")
    st.download_button("Download execution ledger", result.ledger.to_csv(index=False).encode(), "backtest_executions.csv", "text/csv", on_click="ignore")
    if result.orders is not None:
        st.subheader("Liquidity and order fills")
        st.caption("The signed request and fill are measured in price × units. "
                   "Unfilled amounts are canceled before the next independently sized decision.")
        st.dataframe(result.orders, hide_index=True, width="stretch")
        st.download_button("Download order fills", result.orders.to_csv(index=False), "backtest_orders.csv",
                           "text/csv", on_click="ignore")
    st.subheader("Final model allocations")
    st.dataframe(result.allocations.iloc[-1].rename("Weight").to_frame().style.format("{:.2%}"), width="stretch")
with saved:
    st.caption("Save up to five runs for this session. Export the recipe and adjusted prices to keep the inputs; market providers can revise historical prices.")
    run_name = st.text_input("Run name", value=f"{result.config.strategy} · {manifest['run_id'][:6]}", max_chars=80)
    if st.button("Save run to session", icon=":material/bookmark:"):
        collection = dict(st.session_state.get("backtest_saved", {}))
        if manifest["run_id"] not in collection and len(collection) >= 5:
            st.warning("Five runs are already saved. Clear the saved comparison to start a new set.")
        else:
            collection[manifest["run_id"]] = {"name": run_name.strip() or result.config.strategy,
                "equity": result.equity.copy(), "stats": stats, "manifest": manifest,
                "ledger": result.ledger.copy(), "prices": active["prices"].copy(), "volumes": active.get("volumes"),
                "equity_export": pd.concat([result.equity, gross.equity.rename("Zero costs"),
                                             result.costs], axis=1).copy()}
            st.session_state["backtest_saved"] = collection
            st.success("Run saved for this session.")
    collection = st.session_state.get("backtest_saved", {})
    if collection:
        rows, curves = [], {}
        for run_id, run in collection.items():
            rows.append({"Run": run["name"], "ID": run_id, "Start": run["equity"].index[0].date(),
                         "End": run["equity"].index[-1].date(), "Return": run["stats"]["total_return"],
                         "Sharpe": run["stats"]["sharpe"], "Max drawdown": run["stats"]["max_drawdown"]})
            curves[f"{run['name']} · {run_id[:6]}"] = run["equity"] / run["equity"].iloc[0]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Return": st.column_config.NumberColumn(format="percent"),
            "Max drawdown": st.column_config.NumberColumn(format="percent"),
            "Sharpe": st.column_config.NumberColumn(format="%.2f")})
        growth_chart(curves, "Saved runs · each starts at 100", initial_value=100)
        st.caption("Compare dates, universes, benchmark choices and assumptions before comparing outcomes. "
                   "Different windows are shown on their original dates and are not ranked.")
        st.download_button("Download saved run recipes", json.dumps([run["manifest"] for run in collection.values()], indent=2),
                           "saved_backtest_recipes.json", "application/json", on_click="ignore")
        export_id = st.selectbox("Saved run to export", list(collection),
            format_func=lambda run_id: f"{collection[run_id]['name']} · {run_id}", key="_bt_export_saved")
        export_run = collection[export_id]
        export_volumes = export_run.get("volumes")
        cols = st.columns(3 + (export_volumes is not None))
        cols[0].download_button("Download saved input prices", export_run["prices"].to_csv(index_label="Date").encode(),
            f"backtest_{export_id}_prices.csv", "text/csv", on_click="ignore")
        cols[1].download_button("Download saved equity & costs", export_run["equity_export"].to_csv(index_label="Date").encode(),
            f"backtest_{export_id}_equity.csv", "text/csv", on_click="ignore")
        cols[2].download_button("Download saved executions", export_run["ledger"].to_csv(index=False).encode(),
            f"backtest_{export_id}_executions.csv", "text/csv", on_click="ignore")
        if export_volumes is not None:
            cols[3].download_button("Download saved input volumes", export_volumes.to_csv(index_label="Date"),
                                    f"backtest_{export_id}_volumes.csv", "text/csv", on_click="ignore")
        if st.button("Clear saved comparison"):
            st.session_state.pop("backtest_saved", None)
            st.rerun()
    export_volumes = active.get("volumes")
    cols = st.columns(3 + (export_volumes is not None))
    cols[0].download_button("Download run recipe", json.dumps(manifest, indent=2), "backtest_recipe.json", "application/json", on_click="ignore")
    cols[1].download_button("Download equity & costs", pd.concat([result.equity, gross.equity.rename("Zero costs"), result.costs], axis=1).to_csv(index_label="Date").encode(),
                            "backtest_equity.csv", "text/csv", on_click="ignore")
    cols[2].download_button("Download run prices", active["prices"].to_csv(index_label="Date").encode(), "backtest_prices.csv", "text/csv", on_click="ignore")
    if export_volumes is not None:
        cols[3].download_button("Download run volumes", export_volumes.to_csv(index_label="Date"),
                                "backtest_volumes.csv", "text/csv", on_click="ignore")

with st.expander("AI Backtest & Walk-Forward Audit"):
    from common.stress import audit_backtest_result

    st.caption("Audit the active run’s costs and compare its fixed strategy across the initial and later windows.")
    if st.button("Audit active backtest"):
        try:
            st.session_state["_bt_audit"] = {"run_id": manifest["run_id"],
                "output": audit_backtest_result(result, prices=prices, risk_free_rate=rf)}
        except ValueError as exc:
            st.error(str(exc))
    st.markdown("**Refitted walk-forward allocation**")
    st.caption("Fits minimum-volatility weights on 126 observations and tests each subsequent 63-observation window. The separate allocation strategy uses the active run’s capital, base costs and cash yield.")
    if len(prices) < 129:
        st.info("At least 129 common price observations are needed for this walk-forward setup.")
    if st.button("Run walk-forward audit", disabled=len(prices) < 129):
        from common.backtesting import walk_forward_allocation
        try:
            with st.spinner("Refitting allocations across forward windows…"):
                wf = walk_forward_allocation(prices, risk_free_rate=rf, config=result.config)
                wf_audit = audit_backtest_result(wf.result, prices=prices, walk_forward=wf, risk_free_rate=rf)
            st.session_state["_bt_wf_audit"] = {"run_id": manifest["run_id"], "output": wf_audit,
                                                "folds": wf.folds.copy()}
        except (ValueError, RuntimeError) as exc:
            st.error(f"Walk-forward audit could not be completed: {exc}")
    wf_saved = st.session_state.get("_bt_wf_audit")
    if wf_saved and wf_saved["run_id"] == manifest["run_id"]:
        st.write("Refitted walk-forward diagnostics", wf_saved["output"]["walk_forward"])
        st.dataframe(wf_saved["folds"], hide_index=True, width="stretch")
        with st.expander("Walk-forward audit details"):
            st.json(wf_saved["output"])
    audit = st.session_state.get("_bt_audit")
    if audit and audit["run_id"] == manifest["run_id"]:
        output = audit["output"]
        cols = st.columns(3)
        cols[0].metric("Commission", format_value(output["total_commission"], dollars=True))
        cols[1].metric("Slippage", format_value(output["total_slippage"], dollars=True))
        cols[2].metric("Turnover ratio", format_value(output["turnover_ratio"]))
        st.write("Chronological diagnostic", output["walk_forward"])
        with st.expander("Audit details"):
            st.json(output)

with st.expander("Assumptions & limits"):
    st.write("All runs start in cash. A decision at close t trades at the next available common close t+1, after "
             "existing holdings earn that interval's return. Weekly, monthly and quarterly decisions use the first observed "
             "close of a new period. Trend waits for a full moving-average window; momentum waits for its lookback and "
             "then the next scheduled decision. There is no pre-window warm-up history.")
    st.write("Long/Short Trend uses a self-financing proxy account with a 1× gross target. Adverse price moves and "
             "unfilled reductions can leave existing exposure above target. Cash earns the selected effective annual yield "
             "over elapsed calendar days. Open positions are valued at the final adjusted close without a liquidation fee. "
             "Optional impact adds the coefficient times the square root of executed notional divided by ADV to base "
             "slippage. Yahoo futures quotes and volume are proxy inputs, without contract multipliers or an explicit roll schedule.")
    st.write("Yahoo adjusted closes incorporate splits and dividends. Today's selected universe can have survivorship bias; "
             "this is not point-in-time constituent research. Missing observations use the common complete calendar, "
             "without forward-filling. Return intervals can span multiple trading days. Risk ratios use 252 observations "
             "per year and your portfolio risk-free rate; CAGR uses elapsed calendar time. Historical options quotes, "
             "margin simulation, trained models and live execution are outside this daily equity engine.")
    st.caption("Research only. Historical results and diagnostic correlations do not predict future returns. "
               "Run IDs fingerprint settings, prices and any volume inputs. Saved runs last only in this session.")
