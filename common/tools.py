"""Validated shared entry points for in-process and MCP research tools."""
import math
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Callable, Literal

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from common.ai_cache import cache_key
from common.ai_schemas import StrictModel, StressScenarioSpec
from common.portfolio import normalize_symbols, normalized_weights
from common.price_history import clean_prices


class ConstraintValidationError(ValueError):
    """A requested allocation constraint cannot be satisfied."""


class DataUnavailableError(ValueError):
    """The requested complete market data is unavailable."""


class Context(StrictModel):
    tickers: list[str] = Field(min_length=1, max_length=30)
    start_date: str
    end_date: str

    @model_validator(mode='after')
    def check_context(self):
        if normalize_symbols(self.tickers) != self.tickers:
            raise ValueError('Tickers must be unique normalized symbols.')
        try:
            start, end = date.fromisoformat(self.start_date), date.fromisoformat(self.end_date)
        except ValueError as exc:
            raise ValueError('Dates must use YYYY-MM-DD.') from exc
        if start.isoformat() != self.start_date or end.isoformat() != self.end_date:
            raise ValueError('Dates must use YYYY-MM-DD.')
        if start > end:
            raise ValueError('start_date must not be after end_date.')
        return self


class Weighted(Context):
    weights: dict[str, float]

    @model_validator(mode='after')
    def check_weights(self):
        if set(self.weights) != set(self.tickers):
            raise ValueError('Weights must match the requested tickers exactly.')
        normalized_weights(self.tickers, self.weights)
        return self


class AnalyzeArgs(Weighted):
    benchmark: str | None = None

    @model_validator(mode='after')
    def check_benchmark(self):
        if self.benchmark is not None and normalize_symbols([self.benchmark]) != [self.benchmark]:
            raise ValueError('Benchmark must be a normalized ticker.')
        return self


class OptimizeArgs(Context):
    objective: Literal['Maximum Sharpe', 'Minimum volatility', 'Equal weight']
    max_weight: float = Field(gt=0, le=1)

class BacktestArgs(Context):
    strategy: Literal['Buy & hold', 'Periodic rebalance', 'Trend filter', 'Momentum rotation']
    rebalance_freq: Literal['Daily', 'Weekly', 'Monthly', 'Quarterly']
    commission_bps: float = Field(ge=0, le=1000)
    slippage_bps: float = Field(ge=0, le=1000)
    cash_rate: float = Field(ge=0, le=1)
    weights: dict[str, float] | None = None
    initial_capital: float = Field(default=10000.0, gt=0, le=1e12)
    lookback: int = Field(default=63, ge=2, le=504)
    top_n: int = Field(default=2, ge=1)
    include_walk_forward: bool = False

    @model_validator(mode='after')
    def check_weights(self):
        if self.weights is not None:
            if set(self.weights) != set(self.tickers):
                raise ValueError('Weights must match the requested tickers exactly.')
            normalized_weights(self.tickers, self.weights)
        return self

class OptionArgs(StrictModel):
    symbol: str = Field(min_length=1, max_length=25)
    expiry: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}$')

    @model_validator(mode='after')
    def check_option(self):
        if normalize_symbols([self.symbol]) != [self.symbol]:
            raise ValueError('Use a normalized ticker.')
        date.fromisoformat(self.expiry)
        return self


class SmartArgs(StrictModel):
    theme: str = Field(min_length=1, max_length=100)
    tickers: list[str] = Field(min_length=1, max_length=30)

class SqlArgs(StrictModel):
    question_or_sql: str = Field(min_length=1, max_length=20_000)

class SecArgs(StrictModel):
    tickers: list[str] = Field(min_length=1, max_length=30)
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)

class StressArgs(StrictModel):
    tickers: list[str] = Field(min_length=1, max_length=30)
    weights: dict[str, float]
    scenario: StressScenarioSpec
    start_date: str | None = None
    end_date: str | None = None

    @model_validator(mode='after')
    def check_context(self):
        if normalize_symbols(self.tickers) != self.tickers or set(self.weights) != set(self.tickers):
            raise ValueError('Use unique normalized tickers and exactly matching weights.')
        normalized_weights(self.tickers, self.weights)
        if (self.start_date is None) != (self.end_date is None):
            raise ValueError('Provide both dates or neither.')
        if self.start_date is not None:
            Context(tickers=self.tickers, start_date=self.start_date, end_date=self.end_date)
        return self


def _json(value):
    if value is pd.NA or value is pd.NaT:
        return None
    if hasattr(value, 'model_dump'):
        return _json(value.model_dump(mode='json'))
    if isinstance(value, pd.DataFrame):
        return _json(value.to_dict(orient='records'))
    if isinstance(value, pd.Series):
        return _json(value.to_dict())
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    schema: dict
    callable: Callable
    arguments_model: type[StrictModel]

    def invoke(self, arguments: dict) -> dict:
        parsed = self.arguments_model.model_validate(arguments, strict=True)
        args = parsed.model_dump(mode='json')
        return {'arguments': args, 'result': _json(self.callable(**args))}


def get_tool_registry(*, llm_client=None, cache=None, session_frames=None) -> dict[str, ToolDefinition]:
    frames = dict(session_frames) if session_frames is not None else {}
    derived_frames = {}
    form4_cache_key = cache_key('sql-view', 'v_sec_form4_buys')

    def prices(tickers, start_date, end_date):
        frame = frames.get('prices')
        basis = frames.get('price_basis', 'provided prices (basis unspecified)')
        if frame is None:
            if start_date is None or end_date is None:
                raise DataUnavailableError('Provide a date range or session prices.')
            from common.data import get_price_data
            try:
                frame = get_price_data(tickers, start_date, end_date, adjusted=True)
            except Exception as exc:
                raise DataUnavailableError('Adjusted price data is unavailable.') from exc
            basis = 'Yahoo split/dividend-adjusted close'
        frame = clean_prices(frame)
        if start_date is not None:
            frame = frame.loc[(frame.index >= pd.Timestamp(start_date)) & (frame.index <= pd.Timestamp(end_date))]
        if not set(tickers).issubset(frame.columns):
            raise DataUnavailableError('Price data is unavailable for one or more requested tickers.')
        frame = frame.reindex(columns=tickers).dropna(how='any').sort_index()
        if len(frame) < 3:
            raise DataUnavailableError('At least three common price observations are required.')
        return frame, {'price_basis': basis, 'observed_start': frame.index[0].date().isoformat(), 'observed_end': frame.index[-1].date().isoformat(), 'observations': len(frame)}

    def analyze_portfolio(tickers, weights, start_date, end_date, benchmark):
        from common.portfolio import analyze_portfolio as analyze, compare_with_benchmark, relative_stats
        p, context = prices(tickers, start_date, end_date)
        portfolio = analyze(p, weights)
        relative, benchmark_status = None, 'not requested'
        if benchmark:
            try:
                if benchmark in p.columns:
                    bench = p[benchmark]
                elif isinstance(frames.get('prices'), pd.DataFrame) and benchmark in frames['prices'].columns:
                    bench = frames['prices'][benchmark].loc[start_date:end_date]
                elif 'benchmark' in frames and isinstance(frames['benchmark'], pd.Series):
                    bench = frames['benchmark'].loc[start_date:end_date]
                else:
                    from common.data import get_benchmark_data
                    bench = get_benchmark_data(benchmark, start_date, end_date)
                if bench.empty:
                    raise DataUnavailableError('Benchmark data unavailable.')
                aligned, br, _ = compare_with_benchmark(p, bench, weights)
                relative = relative_stats(aligned.returns, br)
                benchmark_status = 'available; relative statistics use common benchmark dates'
            except Exception:
                benchmark_status = 'unavailable; portfolio statistics remain available'
        return {'stats': portfolio.stats(), 'contributions': portfolio.contributions(), 'benchmark_relative': relative, 'benchmark_status': benchmark_status, 'data': context}

    def optimize_portfolio(tickers, start_date, end_date, objective, max_weight):
        from common.optimization import optimize_allocation
        if len(tickers) * max_weight < 1 - 1e-8:
            raise ConstraintValidationError('max_weight times the number of tickers must be at least 1.')
        p, context = prices(tickers, start_date, end_date)
        result = optimize_allocation(p, method=objective, max_weight=max_weight, include_frontier=False)
        mean, vol, sharpe = result.performance(result.weights)
        return {'weights': result.weights, 'method': result.method, 'notice': result.notice, 'expected_return': mean, 'volatility': vol, 'sharpe': sharpe, 'data': context}

    def run_backtest(tickers, strategy, rebalance_freq, start_date, end_date, commission_bps, slippage_bps, cash_rate, weights, initial_capital, lookback, top_n, include_walk_forward):
        from common.backtesting import BacktestConfig, run_backtest as run, walk_forward_allocation
        from common.stress import audit_backtest_result
        p, context = prices(tickers, start_date, end_date)
        config = BacktestConfig(strategy=strategy, frequency=rebalance_freq, commission_bps=commission_bps, slippage_bps=slippage_bps, cash_rate=cash_rate, initial_capital=initial_capital, lookback=lookback, top_n=top_n)
        result = run(p, weights=weights, config=config)
        audit = audit_backtest_result(result, prices=p)
        walk_forward_details = None
        if include_walk_forward:
            try:
                walk_config = replace(config, strategy='Periodic rebalance')
                wf = walk_forward_allocation(p, config=walk_config)
            except ValueError as exc:
                audit['walk_forward_notice'] = f'Refitted allocation audit unavailable. {exc}'
            else:
                wf_audit = audit_backtest_result(wf.result, prices=p, walk_forward=wf)
                audit['walk_forward'] = wf_audit['walk_forward']
                walk_forward_details = {
                    'method': 'Minimum volatility', 'training_observations': 126,
                    'test_observations': 63, 'stats': wf.result.stats(),
                    'audit': wf_audit, 'folds': wf.folds, 'weights': wf.weights.reset_index(),
                    'execution': 'Refitted allocation targets use the requested costs, capital and cash yield.',
                }
        return {'stats': result.stats(), 'audit': audit, 'ledger': result.ledger, 'walk_forward_allocation': walk_forward_details, 'data': context}

    def analyze_option_chain(symbol, expiry):
        from common.options import calculate_max_pain, process_yfinance_data
        chains = frames.get('option_chains', {})
        chain = chains.get((symbol, expiry))
        if chain is None:
            import yfinance as yf
            try:
                ticker = yf.Ticker(symbol)
                raw = ticker.option_chain(expiry)
                history = ticker.history(period='5d', auto_adjust=False, timeout=15)
                if history.empty or (raw.calls.empty and raw.puts.empty):
                    raise DataUnavailableError('Option chain or underlying price unavailable.')
                chain = process_yfinance_data(raw, expiry, float(history['Close'].dropna().iloc[-1]))
            except Exception as exc:
                raise DataUnavailableError('Option chain or underlying price unavailable.') from exc
        if chain.empty:
            raise DataUnavailableError('Option chain unavailable.')
        return {'symbol': symbol, 'expiry': expiry, 'max_pain': calculate_max_pain(chain), 'chain': chain.rename_axis('strike').reset_index()}

    def get_smart_money_signals(theme, tickers):
        from common.smart_money import build_theme_signals, theme_raw_signals
        from common.themes import THEMES
        from common.data import get_ohlcv_data, get_benchmark_data
        from common.sec_edgar import get_insider_buys
        data = frames.get('theme_frames')
        benchmark = frames.get('benchmark')
        end = pd.Timestamp.today().normalize()
        start = end - pd.Timedelta(days=550)
        if data is None or theme not in data:
            try:
                selected = get_ohlcv_data(tickers, start.date(), end.date())
            except Exception as exc:
                raise DataUnavailableError('Theme OHLCV data unavailable.') from exc
            data = {theme: selected}
            # Include one defined comparison basket when available; cap the request.
            comparison = next((key for key in sorted(THEMES) if key != theme), None)
            if comparison:
                try:
                    other = get_ohlcv_data(THEMES[comparison]['tickers'][:9], start.date(), end.date())
                    if other:
                        data[comparison] = other
                except Exception:
                    pass
        if benchmark is None:
            try:
                benchmark = get_benchmark_data('SPY', start.date(), end.date())
            except Exception as exc:
                raise DataUnavailableError('Benchmark data unavailable.') from exc
        fields = data[theme]
        if 'Close' not in fields or not set(tickers).issubset(fields['Close'].columns) or benchmark.empty:
            raise DataUnavailableError('Missing requested theme constituents or benchmark.')
        selected = {field: frame.reindex(columns=tickers) for field, frame in fields.items()}
        data = dict(data, **{theme: selected})
        try:
            insiders = frames.get('insider_buys')
            if insiders is None:
                insiders = get_insider_buys(tickers, max_filings_per_ticker=3)
            insider_status = 'available'
            columns = ['ticker', 'transaction_date', 'shares', 'price']
            if set(columns).issubset(insiders.columns):
                purchases = insiders[columns].rename(columns={'ticker': 'symbol', 'transaction_date': 'date'})
                derived_frames['v_sec_form4_buys'] = purchases.copy()
                if cache is not None:
                    cache.set(form4_cache_key, _json(purchases))
        except Exception:
            insiders, insider_status = pd.DataFrame(), 'unavailable'
        raw = theme_raw_signals(selected, benchmark)
        if raw is None:
            raise DataUnavailableError('Insufficient theme history.')
        raw.pop('theme_index')
        raw.pop('breadth_series')
        return {'theme': theme, 'signals': build_theme_signals(data, benchmark).rename_axis('theme').reset_index(),
                'raw_signals': raw, 'insider_buys': insiders, 'insider_status': insider_status,
                'data': {'start_date': start.date().isoformat(), 'end_date': end.date().isoformat(), 'benchmark': 'SPY', 'price_basis': 'Yahoo adjusted OHLCV'}}

    def query_market_sql(question_or_sql):
        from common.text_to_sql import VIEWS, query_market_sql as query
        sql_frames = {name: frame for name, frame in frames.items() if name in VIEWS}
        sql_frames.update(derived_frames)
        if cache is not None and 'v_sec_form4_buys' not in sql_frames:
            purchases = cache.get(form4_cache_key)
            if purchases is not None:
                sql_frames['v_sec_form4_buys'] = pd.DataFrame.from_records(purchases)
        return query(question_or_sql, llm_client=llm_client, session_frames=sql_frames)

    def search_sec_filings(tickers, query, top_k):
        from common.sec_rag import search_sec_filings as search
        return {'citations': search(tickers, query, top_k, cache=cache, embedder=frames.get('embedder'), embedding_backend_id=frames.get('embedding_backend_id'))}

    def run_macro_stress(tickers, weights, scenario, start_date, end_date):
        from common.stress import apply_macro_stress
        if start_date is None and frames.get('prices') is None:
            today = date.today()
            start_date = (today - timedelta(days=365)).isoformat()
            end_date = today.isoformat()
        p, context = prices(tickers, start_date, end_date)
        context.update(requested_start=start_date, requested_end=end_date)
        return {'stress': apply_macro_stress(p, weights, StressScenarioSpec.model_validate(scenario, strict=True)), 'data': context}

    definitions = [
        (analyze_portfolio, AnalyzeArgs, 'Calculate portfolio returns, risk and attribution from adjusted closes.'),
        (optimize_portfolio, OptimizeArgs, 'Estimate portfolio weights using a specified objective and per-asset cap.'),
        (run_backtest, BacktestArgs, 'Backtest a strategy after costs and audit its ledger and walk-forward results.'),
        (analyze_option_chain, OptionArgs, 'Calculate option Greeks and max pain for an exact ticker and expiry.'),
        (get_smart_money_signals, SmartArgs, 'Analyze price/volume accumulation and SEC Form 4 buys for a theme.'),
        (query_market_sql, SqlArgs, 'Slice, aggregate or chart curated market and session data with read-only SQL.'),
        (search_sec_filings, SecArgs, 'Find dated, verbatim passages in company SEC reports.'),
        (run_macro_stress, StressArgs, 'Calculate how an explicit macro shock changes portfolio loss and volatility.'),
    ]
    def register(fn, model, description):
        def call(**arguments):
            parsed = model.model_validate(arguments, strict=True)
            return _json(fn(**parsed.model_dump(mode='json')))

        return ToolDefinition(fn.__name__, description, model.model_json_schema(), call, model)

    return {fn.__name__: register(fn, model, desc) for fn, model, desc in definitions}
