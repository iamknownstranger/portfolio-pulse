# Portfolio Pulse

A Streamlit investment research workspace for understanding portfolio performance, managing model allocations, and exploring markets across asset classes.

## Start locally

Use Python 3.11 or later:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

`1_💼_Portfolio_Pulse.py` is an equivalent entrypoint for existing Streamlit Community Cloud deployments. The `.devcontainer/` setup is also available for VS Code and Codespaces.

## High-throughput Rust risk stream

Run the load test from the repository root with Rust 1.87 or later. It uses the standard library and defaults to 20 million synthetic events.

```sh
cargo run --release --locked --manifest-path streaming/Cargo.toml
```

```mermaid
flowchart LR
    source["Synthetic quotes and fills"] --> route["Route by instrument"]
    route --> queues["Bounded batch queues"]
    queues --> workers["Partition workers"]
    workers --> journal["Append-only partition logs"]
    workers -->|After append| risk["Incremental P&L and stress"]
    risk --> merge["Portfolio snapshot collector"]
    merge --> live["Live terminal and SSE"]
    journal --> replay["Fresh journal replay"]
    replay --> check["Closing reconciliation"]
    merge --> check
    source --> reference["Independent closing valuation"]
    reference --> check
```

One worker owns each partition's instruments. The source waits when its bounded queues fill. Workers append batches before applying them, then update P&L and two stress scenarios from changes in cash and marked notional. The collector combines the latest published state from each partition. A partition-local ID bitmap suppresses the duplicate trade, an old quote is retained in the journal without replacing a newer mark, and a delayed closing quote still updates its instrument. Separate [minute replay](#replayable-risk-demo) shows how a late quote restates historical snapshots.

### Throughput and latency

Local release-mode runs processed 100 million source events across 4,096 instruments on an Apple M5 Max. The same workload produced an exact close with both partition counts.

| Partitions | Journaled events/s | Ingest duration | p95 first record to portfolio publication |
| ---: | ---: | ---: | ---: |
| 1 | 30.3 million | 3.298 s | 0.215 ms |
| 8 | 98.7 million | 1.013 s | 0.488 ms |

Both runs reported **$0.000000 absolute error** for closing P&L, broad sell-off and sector rotation after comparing the live close, fresh journal replay and independent batch valuation. Add `-- --events 100000000` to reproduce the load and `--partitions 1` to select the single-worker run.

Throughput includes synthetic generation, bounded queueing, local journal writes, risk updates, publication and final file sync. Journals use 20 bytes per record, about 2 GB for the 100-million-event run. Latency samples measure the first record in each batch through publication in the in-process collector. The live feeds sample that state every 250 ms. These are short single-machine runs with OS-buffered writes, final sync, and loopback-only streaming. Files are checked for completeness and corruption during replay.

### Watch live risk and recover a run

Use the paced mode to keep a live feed running for about 20 seconds. Once it prints the SSE URL, connect a second terminal to observe snapshots while ingestion is still in flight.

```sh
cargo run --release --locked --manifest-path streaming/Cargo.toml -- --events 2000000 --rate 100000 --live-port 8080
```

```sh
curl --no-buffer http://127.0.0.1:8080/events
```

The feed reports record counts, duplicate and stale-quote counts, P&L in cents, and stress P&L in microdollars. Snapshots combine the latest batch from each partition as it arrives. The closing reconciliation runs after the journal is sealed. A disagreement or an invalid journal causes a nonzero exit.

Add `--log-dir ./risk-journal` to retain a run in a new directory. The default creates and removes a temporary journal.

```sh
cargo run --release --locked --manifest-path streaming/Cargo.toml -- replay ./risk-journal
```

## Replayable risk demo

From the repository root, run a full synthetic trading day with Python 3.11 or later. The demo uses the standard library and runs offline.

```sh
python3 -m scripts.replay_risk
```

The demo streams 1,562 unique prices and fills over a 09:30–16:00 ET session for four long/short USD positions. After the close it resends a trade with the original event ID and delivers the 15:57 energy quote. The duplicate leaves all snapshots unchanged. The late quote triggers replay from the 15:56 checkpoint, restating 15:57 through 16:00. At matching event minutes, event IDs break ties lexicographically. Marks carry forward until superseded, and conflicting payloads with a reused ID are rejected.

Intraday P&L is marked holdings plus signed fill cash flows, less the opening value. Each stress result is incremental P&L versus the current unshocked book after applying a percentage shock to each instrument's mark.

The independent batch calculation reads the complete source ledger. It values opening shares and each fill directly at the cutoff marks, then reprices the ending shares under each scenario. The command prints the closing reconciliation, the maximum absolute error across all 391 minute snapshots, and the late-event restatement. It exits nonzero if the values or the expected duplicate and late-event behavior diverge.

| Closing metric (USD) | Replayed close | Batch close | Maximum minute error |
| --- | ---: | ---: | ---: |
| Intraday P&L | 466.300000 | 466.300000 | 0.000000 |
| Broad sell-off | -3,524.160000 | -3,524.160000 | 0.000000 |
| Sector rotation | -3,814.304000 | -3,814.304000 | 0.000000 |

One local run measured **2.62 µs p95** per applied event and **8.29 µs** for the late update that revised four minutes. The command reports fresh nearest-rank p95 timings for all applied events, including the late quote. Timings cover in-memory ingestion and snapshot updates on the machine running the demo. The model uses whole shares and fixed-point USD, with no fees, financing or external cash flows.

## Portfolio workflow

1. Start with the deterministic AAPL, MSFT, GOOGL, AMZN and NVDA model. Open **Portfolio settings** in the sidebar to paste up to 30 tickers or adjust the model's date range and benchmark.
2. Select dates, a benchmark and an annual risk-free rate. Click **Update analysis** to apply the filters. They persist when switching portfolio pages.
3. Use **Holdings & Exposure** to enter model weights totalling 100%, or reset to equal weights. The same model drives portfolio performance, risk and rebalancing.
4. Review growth, drawdowns, return attribution, monthly performance and correlations.
5. In **Rebalancing & Optimization**, choose maximum Sharpe, minimum volatility or equal weight, set a per-asset cap, and export an illustrative dollar rebalance plan.
6. Download adjusted prices, returns, model growth, allocation or attribution CSVs. Use **Refresh market data** to reload cached prices.
7. Open **Backtest** to compare buy & hold, periodic rebalance, trend-filter and momentum-rotation rules with delayed execution, commissions, slippage and cash. Inspect the benchmark, ledger, signal evidence and chronological stability; save up to five runs in the session or export their recipes and prices.

The portfolio analytics are a hypothetical fully invested model rebalanced to fixed weights at every observed common close. They exclude costs, taxes and cash flows. **Backtest** has its own execution contract: decisions execute at the next common close, holdings drift between rebalances, costs are self-funded and unused capital stays in cash. Custom weights are not imported brokerage positions, and no trades are executed. Settings persist within the current session.

In **Rebalancing & Optimization**, **Backtest this target** copies a proposed allocation for a cost-aware retrospective test; those fitted weights remain in-sample. **Forward validation** instead re-estimates the allocation on trailing prices for each fold and evaluates it on later observations, alongside equal weight on the same execution schedule. Performance Analytics adds single-asset signal history, distribution, forward-return scatter and deciles. Risk Wall adds dated drawdown and recovery episodes.

## Commodity and freight derivatives

- **Backtest** has a **Dry Bulk & Commodities (30 to 60d)** preset that applies a 45-session long/short trend rule to BDRY, copper, corn, wheat, soybeans and Brent. Signals execute at the next common close. The impact and participation controls use the prior 20 common sessions of dollar volume. The gross target is capped at 1×. Price gaps or partial reductions can leave actual exposure above that level. Use **Validation** to set the in-sample cutoff and run the out-of-sample Sharpe heatmap. Open **Trade ledger** to inspect partial fills. The backtest represents futures exposure with synthetic fractional positions on daily ticker closes.
- **Commodities** adds a **Dry Bulk & Agri Freight** group and **Freight & Futures Curve** analytics. Illustrative C5TC and P5TC curves show calendar spreads, annualized roll yield and curve regimes. The GOGL series is historical. The monthly FFA simulator shows how each published fixing enters the arithmetic-average settlement and how a spot shock's effect declines as fewer fixings remain. [Baltic Exchange settlement methodology](https://www.balticexchange.com/en/FFAS/How-to-trade-an-FFA/Part-four-Settlement.html)
- **Risk Wall → Clearing & margin recon** compares signed lots, settlement marks, variation margin and fees by contract, tenor and exchange. Switch between clean and broken sample books, upload normalized USD statements, or inspect the event-time replay of the sample close. The upload panel lists the required columns and the opening-lot and trade-cost fields for intraday fills. The CSV includes contract breaks and portfolio cash totals.
- **Option Chain → Futures & Commodity Options (Black-76)** prices European futures options and plots the model premium and expiry payoff. Adjust the futures price, strike, time, rate and implied volatility to inspect the discounted Greeks. [CME options model conventions](https://www.cmegroup.com/market-data/quikstrike/faq-quikvol-option-volatility-data.html)

## Dashboards

| Group | Tools |
| --- | --- |
| Equities — Linear | Portfolio Pulse, Index Insights, Risk Wall, Performance Analytics, Backtest, Rebalancing & Optimization, Holdings & Exposure |
| Equities — Non-Linear | NSE index option chains, Yahoo fallback, Greeks, Max Pain, open-interest and implied-volatility charts |
| Fixed Income | Treasury yield curve, slope/inversion, DXY and VIX gauges |
| Commodities | Futures performance, rolling volatility and return correlations |
| Digital Assets | Crypto risk/return metrics with 365-day annualization, drawdowns, ETH/BTC strength and traditional-asset correlations |
| Thematic & Flows | Smart Money Radar: thematic accumulation scores, lifecycle stages, rotation, stage changes and SEC filing confirmation |
| AI Research | AI Research Copilot, governed market SQL, filing evidence, stress tests and backtest audits |

The overview leads with total return, annual volatility, maximum drawdown and Sharpe. Tabs provide asset details, return correlations and exports. Portfolio analytics use a shared, UI-independent calculation engine; benchmark prices align before returns are calculated.

Equities — Linear is the first sidebar section, expanded by default, and Portfolio Pulse is the landing page. Categories with a single dashboard remain direct links under the category name.

The shared workspace theme includes a branded sidebar, consistent research headers, metric cards, compact tabs, and coordinated chart colors. On phones, the sidebar starts collapsed and portfolio KPIs use a two-column grid. Presentation lives in `common/presentation.py` and `assets/workspace.css`, separate from the calculation engine.

## Market data and assumptions

Portfolio analytics use Yahoo split/dividend-adjusted closes. Index symbols such as the S&P 500 (`^GSPC`) are price indices and exclude reinvested dividends; SPY and QQQ ETF benchmark choices are available for adjusted-price comparisons. Dates are inclusive. Prices are cached for up to one hour.

The raw-close DuckDB store is used by other data consumers only when all requested symbols and date bounds are covered. It has no market-data table in the supplied checkout. The market-cap membership archive ends on **19 March 2025**. Index Insights labels archive dates, holds selected membership fixed, and calculates returns from asset prices rather than changes in market caps. The Top 100 US benchmark uses a historical CSV universe, not a live point-in-time ranking.

Risk metrics use 252 observations per year for equities. Drawdowns include the initial investment; VaR, expected shortfall and EWMA VaR share a one-observation horizon. Model weights remain fixed when price dates are missing; common complete dates are used without forward-filling, with excluded rows disclosed. Consecutive observations can then span multiple trading days. Optimization estimates are in-sample, not forecasts.

### Smart Money Radar

The radar combines two evidence layers:

- **Price/volume accumulation proxies:** Chaikin Money Flow, dollar-volume thrust, relative-strength acceleration and breadth. These are not measured institutional fund flows.
- **SEC EDGAR filings:** Form 4 open-market purchases (`P` only) and 13F institutional position changes. 13F filings can lag quarter end by 45 days.

For SEC fair access, set a monitored contact address in the request User-Agent:

```sh
export SEC_CONTACT_EMAIL="you@example.com"
```

## AI Research Copilot

Open **AI Research** in the sidebar. **Cached demo** replays five recorded workflows without an API key or a network request from the Copilot. The return, stress and backtest examples use synthetic prices. The SEC example links to the original filings.

1. Compare portfolio risk with a constrained minimum-volatility allocation.
2. Inspect a DuckDB binder error, the repaired SQL and its resulting chart.
3. Read verbatim Apple and NVIDIA risk-factor excerpts with EDGAR citations.
4. Preview the hypothetical **2022 Rate Spike + 25% Semis Shock** and compare before and after loss estimates.
5. Examine execution costs, turnover and walk-forward Sharpe in a backtest audit.

**Live BYOK** connects to OpenAI, Gemini, Groq, OpenRouter or a deployment-approved OpenAI-compatible endpoint. Select a model that supports Chat Completions function calling and JSON Schema output. The key is held in the current Streamlit session. Live research sends the question, relevant portfolio context and tool evidence to the selected provider. The trace shows provider-reported tokens, elapsed time, cache hits and a cost estimate when the provider and model have a known rate.

For another compatible endpoint, set the **server-side** environment variable `PORTFOLIO_PULSE_COMPATIBLE_BASE_URL` to its trusted API base URL. For local Ollama, this can be `http://127.0.0.1:11434/v1`. The Streamlit app runs the tools in-process on Community Cloud through its existing entrypoint.

Quantitative findings come from deterministic tool results. The Copilot shows input and output evidence, and records up to three explicit repairs for supported input and SQL errors. Review the structured diff and click **Apply proposed change** to update the current session’s weights, stress scenario or backtest settings. The **Risk Wall** also previews described scenarios, and **Backtest** can audit an active run or run a separate refitted allocation audit.

## Governed DuckDB Text-to-SQL

The Copilot and MCP use the same SELECT-only SQL engine. It validates each query with sqlglot, limits results to 500 rows, and runs against isolated semantic views with DuckDB external access disabled. The file-backed sources are opened read-only. See **Auditable SQL** for the final query and **Execution, repair & telemetry** for the original and repaired inputs. Suitable query results receive a Plotly chart.

| View | Data |
| --- | --- |
| `v_price_history` | Symbol, date and close from the local market store or the active backtest’s adjusted session prices |
| `v_sp500_membership` | Historical U.S. market-cap snapshots from the archive. The name is retained for schema compatibility. |
| `v_trade_ledger` | Signal dates, executions and costs from the active session backtest |
| `v_sec_form4_buys` | Available cached Form 4 open-market purchases |
| `v_us_company_snapshot` | Shipped U.S. company snapshot with market cap and prices denominated in INR |

The bundled market store has no price table. Run a backtest to make its prices and trade ledger available to Copilot SQL in the same session. Filing search retrieves the latest available annual risk factors, quarterly MD&A and current reports through EDGAR. Local hybrid retrieval combines BM25 with cosine ranking over cached hash embeddings. Python callers can supply an embedding backend to the registry.

## Run MCP with Claude Desktop or Cursor

Install the project dependencies in a virtual environment. Add this entry to Claude Desktop’s `claude_desktop_config.json` or Cursor’s `.cursor/mcp.json`, using absolute paths to the checkout and its Python executable. [Claude Desktop setup](https://py.sdk.modelcontextprotocol.io/v1/get-started/real-host/) · [Cursor MCP configuration](https://cursor.com/docs/mcp)

```json
{
  "mcpServers": {
    "portfolio-pulse": {
      "command": "/absolute/path/to/portfolio-pulse/.venv/bin/python",
      "args": ["/absolute/path/to/portfolio-pulse/mcp_server.py"]
    }
  }
}
```

The default stdio transport exposes all eight tools plus `portfolio://schema/views` and `portfolio://meta/engine-version`. The MCP host can generate a SELECT statement from the schema without configuring an LLM key on the MCP server. A local standalone instance can serve Streamable HTTP at `http://127.0.0.1:8000/mcp`.

```sh
python mcp_server.py --check
python mcp_server.py --http --host 127.0.0.1 --port 8000
```

## Run offline AI evals

```sh
pip install -r requirements-dev.txt
pytest -q tests/test_ai_evals.py
```

The evals use scripted provider responses, archived or synthetic data, and local DuckDB. They check tool routing, SQL policy and bounded repairs, numeric faithfulness, SEC citations and demo integrity. CI runs them as part of the full offline suite.

## Development and tests

```sh
pip install -r requirements-dev.txt
pytest -q
python -m py_compile streamlit_app.py mcp_server.py common/*.py views/*.py
python scripts/check_streamlit_startup.py
python mcp_server.py --check
```

Tests include portfolio math, optimizer constraints, provider adapters, archived membership, options, thematic scoring and SEC parsers. Streamlit integration tests exercise routing, persistent filters, allocations and provider failure states using deterministic data. CI also starts a real server and verifies its health, HTML, JavaScript and favicon responses with gzip enabled.

Keep the Starlette compatibility pin in `requirements.txt`: Streamlit 1.58's gzip middleware is incompatible with Starlette 1.x. An import check or healthy server response alone does not catch its static-file HTTP 500 error.

See [the product and architecture review](docs/PRODUCT_REVIEW.md) for the codebase map, corrected behaviors, model contract and prioritized next improvements.

See [Backtest research and methodology](docs/BACKTEST_RESEARCH.md) for the Backtest.ai analysis, feature placement, execution timing, validation contracts, exported-run provenance and remaining data limitations. Backtesting uses daily closes for stock, ETF and commodity price series. Options-chain snapshots do not provide historical options fills. Signal diagnostics and selected-universe simulations do not remove survivorship or research-selection bias.

The [EGM review and test record](docs/reviews/backtest-egm/REVIEW_REPORT.md) traces fresh-context findings to regression tests and repairs, with final browser/export and startup evidence.
