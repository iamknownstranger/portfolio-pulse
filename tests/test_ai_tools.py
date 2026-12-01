import asyncio
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import ValidationError

from common.tools import ConstraintValidationError, DataUnavailableError, get_tool_registry
from mcp_server import create_server


@pytest.fixture
def registry():
    index = pd.bdate_range('2023-01-02', periods=180)
    t = np.arange(len(index))
    prices = pd.DataFrame({'AAA': 100 * np.exp(.0004*t + .01*np.sin(t/4)), 'BBB': 80 * np.exp(.0002*t + .008*np.cos(t/7))}, index=index)
    return get_tool_registry(session_frames={'prices': prices, 'price_basis': 'synthetic adjusted'})


def context():
    return {'tickers': ['AAA', 'BBB'], 'start_date': '2023-01-02', 'end_date': '2023-09-08'}


def test_portfolio_validation_and_json(registry):
    args = dict(context(), weights={'AAA': .5, 'BBB': .5}, benchmark=None)
    output = registry['analyze_portfolio'].invoke(args)
    assert output['arguments'] == args
    assert output['result']['data']['price_basis'] == 'synthetic adjusted'
    assert set(output['result']['contributions']) == {'AAA', 'BBB'}
    json.dumps(output, allow_nan=False)
    assert registry['analyze_portfolio'].callable(**args) == output['result']
    with pytest.raises(ValidationError):
        registry['analyze_portfolio'].invoke(dict(args, weights={'AAA': .5}))
    with pytest.raises(ValidationError):
        registry['analyze_portfolio'].invoke(dict(args, extra=True))


def test_optimizer_constraint_precedes_data_access(registry):
    with pytest.raises(ConstraintValidationError):
        registry['optimize_portfolio'].invoke(dict(context(), objective='Minimum volatility', max_weight=.4))
    output = registry['optimize_portfolio'].invoke(dict(context(), objective='Equal weight', max_weight=.6))
    assert output['result']['weights'] == {'AAA': .5, 'BBB': .5}


def test_backtest_and_walk_forward(registry):
    args = dict(context(), strategy='Periodic rebalance', rebalance_freq='Monthly', commission_bps=1.0, slippage_bps=5.0, cash_rate=0.0)
    fixed = registry['run_backtest'].invoke(args)
    assert fixed['result']['audit']['walk_forward']['mode'] == 'fixed_strategy_chronological_holdout'
    assert fixed['result']['ledger']
    walk = registry['run_backtest'].invoke(dict(args, include_walk_forward=True))
    assert walk['result']['audit']['walk_forward']['mode'] == 'walk_forward'
    assert walk['result']['audit']['walk_forward']['folds']


def test_stress_and_missing_data(registry):
    args = {'tickers': ['AAA', 'BBB'], 'weights': {'AAA': .5, 'BBB': .5}, 'scenario': {'name': 'shock', 'description': 'test', 'asset_shocks': {'AAA': -.2}}}
    result = registry['run_macro_stress'].invoke(args)
    assert result['result']['stress']['immediate_shock_return'] == pytest.approx(-.1)
    with pytest.raises(DataUnavailableError):
        registry['run_macro_stress'].invoke(dict(args, tickers=['AAA', 'CCC'], weights={'AAA': .5, 'CCC': .5}))


def test_macro_stress_defaults_to_a_disclosed_price_window(monkeypatch):
    import common.data as data

    def prices(symbols, start, end, *, adjusted):
        assert adjusted
        assert (pd.Timestamp(end) - pd.Timestamp(start)).days == 365
        return pd.DataFrame({symbols[0]: [100., 101., 99.]}, index=pd.date_range(end=end, periods=3))

    monkeypatch.setattr(data, 'get_price_data', prices)
    result = get_tool_registry()['run_macro_stress'].callable(
        tickers=['AAA'], weights={'AAA': 1.0}, scenario={'name': 'Shock', 'description': 'Hypothetical'},
    )
    assert result['data']['requested_end'] == result['data']['observed_end']
    assert result['data']['price_basis'] == 'Yahoo split/dividend-adjusted close'


def test_sql_and_mcp_schema(registry):
    result = registry['query_market_sql'].invoke({'question_or_sql': 'SELECT 1 AS value'})
    assert result['result']['rows'][0]['value'] == 1
    server = create_server(registry=registry)
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    for name, tool in registry.items():
        advertised = tools[name]
        assert advertised.inputSchema == tool.schema
        assert advertised.annotations.readOnlyHint is True


def test_stdio_round_trip_preserves_registry_validation():
    async def check():
        script = Path(__file__).resolve().parents[1] / 'mcp_server.py'
        parameters = StdioServerParameters(command=sys.executable, args=[str(script)])
        async with stdio_client(parameters) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                assert len((await session.list_tools()).tools) == 8
                assert {str(item.uri) for item in (await session.list_resources()).resources} == {
                    'portfolio://schema/views', 'portfolio://meta/engine-version',
                }
                result = await session.call_tool('query_market_sql', {'question_or_sql': 'SELECT 42 AS answer'})
                assert result.structuredContent['result']['rows'] == [{'answer': 42}]
                rejected = await session.call_tool(
                    'query_market_sql', {'question_or_sql': 'SELECT 42', 'unsupported': True},
                )
                assert rejected.isError

    asyncio.run(check())


def test_live_option_provider(monkeypatch, registry):
    import yfinance
    from types import SimpleNamespace
    calls = pd.DataFrame({'strike': [100.], 'impliedVolatility': [.2], 'openInterest': [4], 'lastPrice': [5.], 'volume': [1]})
    class Ticker:
        def __init__(self, symbol): assert symbol == 'AAA'
        def option_chain(self, expiry):
            assert expiry == '2027-12-31'
            return SimpleNamespace(calls=calls, puts=calls)
        def history(self, **kwargs): return pd.DataFrame({'Close': [100.]})
    monkeypatch.setattr(yfinance, 'Ticker', Ticker)
    result = registry['analyze_option_chain'].invoke({'symbol': 'AAA', 'expiry': '2027-12-31'})['result']
    assert result['max_pain'] == 100
    assert 'CE_Delta' in result['chain'][0]


def test_live_smart_money_providers(monkeypatch):
    import common.data as data
    import common.sec_edgar as sec
    index = pd.bdate_range('2024-01-01', periods=300)
    def ohlcv(tickers, start, end):
        close = pd.DataFrame({ticker: np.arange(300) + 100. for ticker in tickers}, index=index)
        return {'Close': close, 'High': close+1, 'Low': close-1, 'Volume': close*100}
    monkeypatch.setattr(data, 'get_ohlcv_data', ohlcv)
    monkeypatch.setattr(data, 'get_benchmark_data', lambda *a: pd.Series(np.arange(300)+100., index=index))
    monkeypatch.setattr(sec, 'get_insider_buys', lambda *a, **k: pd.DataFrame([{'ticker': 'AAA'}]))
    result = get_tool_registry()['get_smart_money_signals'].invoke({'theme': 'test', 'tickers': ['AAA', 'BBB', 'CCC']})['result']
    assert result['raw_signals']['constituents'] == 3
    assert result['insider_buys'][0]['ticker'] == 'AAA'


def test_requested_backtest_survives_walk_forward(registry):
    args = dict(context(), strategy='Buy & hold', rebalance_freq='Weekly', commission_bps=1.0, slippage_bps=5.0, cash_rate=0.0, weights={'AAA': .8, 'BBB': .2})
    baseline = registry['run_backtest'].invoke(args)['result']
    with_walk = registry['run_backtest'].invoke(dict(args, include_walk_forward=True))['result']
    assert with_walk['stats'] == baseline['stats']
    assert with_walk['ledger'] == baseline['ledger']
    assert with_walk['walk_forward_allocation']['method'] == 'Minimum volatility'


def test_insider_results_are_available_to_sql(monkeypatch):
    import common.data as data
    import common.sec_edgar as sec
    idx = pd.bdate_range('2024-01-01', periods=100)
    def ohlcv(tickers, *args):
        close = pd.DataFrame({t: np.arange(100.) + 100 for t in tickers}, index=idx)
        return {'Close': close, 'High': close + 1, 'Low': close - 1, 'Volume': close * 10}
    monkeypatch.setattr(data, 'get_ohlcv_data', ohlcv)
    monkeypatch.setattr(data, 'get_benchmark_data', lambda *a: pd.Series(np.arange(100.) + 100, index=idx))
    monkeypatch.setattr(sec, 'get_insider_buys', lambda *a, **kw: pd.DataFrame([{'ticker': 'AAA', 'transaction_date': '2024-01-02', 'shares': 5., 'price': 10.}]))
    registry = get_tool_registry()
    registry['get_smart_money_signals'].invoke({'theme': 'test', 'tickers': ['AAA']})
    result = registry['query_market_sql'].invoke({'question_or_sql': 'SELECT symbol, shares FROM v_sec_form4_buys'})
    assert result['result']['rows'] == [{'symbol': 'AAA', 'shares': 5.0}]
