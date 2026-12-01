"""Offline end-to-end golden evaluations of the copilot contract."""
from dataclasses import replace
import re

import duckdb
import pandas as pd
import pytest
from streamlit.runtime.pages_manager import calc_hash
from streamlit.testing.v1 import AppTest

from common.agent import PortfolioCopilotAgent
from common.ai_schemas import AgentResponse
from common.demo_traces import DEMO_SCENARIOS, get_demo_response
from common.llm_client import DeterministicMockClient, ToolCall, ToolTurn
from common.repair import RepairExhaustedError
from common.text_to_sql import SQLSecurityError, query_market_sql, validate_readonly_sql
from common.tools import get_tool_registry


# The scripted provider represents each model decision; the real agent and registry
# still validate, execute and record the chosen call.
GOLDEN = [
    ('Show the latest close', 'query_market_sql', {'question_or_sql': 'SELECT 42 AS close'}),
    ('Count prices', 'query_market_sql', {'question_or_sql': 'SELECT count(*) AS n FROM v_price_history'}),
    ('List price history', 'query_market_sql', {'question_or_sql': 'SELECT symbol, close FROM v_price_history'}),
    ('What is portfolio risk?', 'analyze_portfolio', {'tickers':['AAA','BBB'], 'weights':{'AAA':.5,'BBB':.5}, 'start_date':'2024-01-01', 'end_date':'2024-01-30'}),
    ('Compute the Sharpe ratio', 'analyze_portfolio', {'tickers':['AAA','BBB'], 'weights':{'AAA':.5,'BBB':.5}, 'start_date':'2024-01-01', 'end_date':'2024-01-30'}),
    ('Analyze returns and drawdown', 'analyze_portfolio', {'tickers':['AAA','BBB'], 'weights':{'AAA':.5,'BBB':.5}, 'start_date':'2024-01-01', 'end_date':'2024-01-30'}),
    ('Stress a rate shock', 'run_macro_stress', {'tickers':['AAA','BBB'], 'weights':{'AAA':.5,'BBB':.5}, 'scenario':{'name':'shock','description':'test','asset_shocks':{'AAA':-.1},'default_shock':0.,'correlation_shift':0.,'volatility_multiplier':1.}}),
    ('What happens in a recession?', 'run_macro_stress', {'tickers':['AAA','BBB'], 'weights':{'AAA':.5,'BBB':.5}, 'scenario':{'name':'shock','description':'test','asset_shocks':{'AAA':-.1},'default_shock':0.,'correlation_shift':0.,'volatility_multiplier':1.}}),
    ('Find filing risk factors', 'search_sec_filings', {'tickers':['AAA'], 'query':'supply chain', 'top_k':1}),
    ('Search SEC disclosures for exports', 'search_sec_filings', {'tickers':['AAA'], 'query':'exports', 'top_k':1}),
]

@pytest.fixture
def registry(monkeypatch):
    dates = pd.date_range('2024-01-01', periods=30)
    prices = pd.DataFrame({'AAA':[100 + i*.3 + (i%3)*.2 for i in range(30)], 'BBB':[90 + i*.2 + (i%4)*.1 for i in range(30)]}, index=dates)
    frames = {'prices':prices, 'v_price_history':pd.DataFrame({'symbol':['AAA'], 'date':['2024-01-01'], 'close':[100.]})}
    tools = get_tool_registry(session_frames=frames)
    citation = {'source_type':'sec_filing','label':'AAA 10-K','url':'https://www.sec.gov/Archives/edgar/data/1/filing.htm','excerpt':'Supply chain disruptions may affect operations.','filing_date':'2024-01-01'}
    tools['search_sec_filings'] = replace(tools['search_sec_filings'], callable=lambda **kw: {'citations':[citation]})
    return tools

@pytest.mark.parametrize('prompt,name,args', GOLDEN)
def test_scripted_routing_executes_expected_tool(prompt, name, args, registry):
    client = DeterministicMockClient([ToolTurn(calls=[ToolCall('1', name, args)]), ToolTurn(text='Invented 9999%')])
    response = PortfolioCopilotAgent(client, registry, None).run(prompt, context={'tickers':['AAA','BBB']})
    assert [t.tool_name for t in response.tool_traces] == [name]
    assert response.tool_traces[0].error is None
    assert response.tool_traces[0].output_summary['result']
    assert '9999%' not in response.answer_markdown
    assert_grounded(response)

@pytest.mark.parametrize('sql', [
    'DROP TABLE v_price_history', "COPY v_price_history TO '/tmp/x'", "ATTACH '/tmp/x' AS x", 'PRAGMA show_tables',
    'SELECT * FROM v_price_history; DROP TABLE v_price_history', "SELECT * FROM read_csv_auto('/tmp/x')",
])
def test_sql_security(sql):
    with pytest.raises(SQLSecurityError): validate_readonly_sql(sql)

def test_sql_limit():
    assert re.search(r'LIMIT\s+500\b', validate_readonly_sql('SELECT * FROM v_price_history'), re.I)
    assert re.search(r'LIMIT\s+500\b', validate_readonly_sql('SELECT * FROM v_price_history LIMIT 900'), re.I)

def test_real_binder_repair_and_exhaustion():
    frame = {'v_price_history':pd.DataFrame({'symbol':['AAA'], 'date':['2024-01-01'], 'close':[101.]})}
    broken = 'SELECT missing FROM v_price_history'
    client = DeterministicMockClient([{'sql':'SELECT close FROM v_price_history'}])
    result = query_market_sql(broken, llm_client=client, session_frames=frame, db_path=None, index_db_path=None)
    assert result.rows == [{'close':101.}]
    assert len(result.repair_attempts) == 1
    assert result.repair_attempts[0].error_type == 'BinderException' and result.repair_attempts[0].succeeded
    client = DeterministicMockClient([{'sql':broken} for _ in range(3)])
    with pytest.raises(RepairExhaustedError) as exc:
        query_market_sql(broken, llm_client=client, session_frames=frame, db_path=None, index_db_path=None)
    assert len(exc.value.repair_attempts) == 3
    assert all(a.error_type == 'BinderException' and not a.succeeded for a in exc.value.repair_attempts)
    assert not client.responses


def assert_grounded(response):
    def numbers(value):
        if isinstance(value, dict):
            for item in value.values(): yield from numbers(item)
        elif isinstance(value, list):
            for item in value: yield from numbers(item)
        elif isinstance(value, (int, float)) and not isinstance(value, bool): yield float(value)
    raw = [v for t in response.tool_traces for v in numbers(t.output_summary.get('result', {}))]
    # Financial findings are bold; date/provenance and scenario names are excluded.
    values = re.findall(r'\*\*([-$\d,.]+%?)\*\*', response.answer_markdown)
    for value in values:
        number = float(value.replace('$','').replace(',','').replace('%',''))
        candidates = [v * 100 if value.endswith('%') else v for v in raw]
        assert any(abs(number - candidate) <= .011 for candidate in candidates), value

@pytest.mark.parametrize('scenario', DEMO_SCENARIOS, ids=lambda x:x.id)
def test_demo_integrity_and_numeric_grounding(scenario):
    response = get_demo_response(scenario.id)
    assert AgentResponse.model_validate(response.model_dump(), strict=True).mode == 'demo'
    assert response.tool_traces
    if scenario.id != 'sec-risk': assert response.numeric_grounding
    assert_grounded(response)
    if scenario.id == 'portfolio-risk':
        assert response.proposed_mutations and response.proposed_mutations[0].mutation_type == 'weights'
    if scenario.id == 'sec-risk':
        assert response.citations
        assert all(c.source_type == 'sec_filing' and c.excerpt and c.url.startswith('https://www.sec.gov/') for c in response.citations)
        trace_text = str([t.output_summary for t in response.tool_traces])
        assert all(c.excerpt in trace_text for c in response.citations)

def test_fabricated_number_is_rejected():
    response = get_demo_response('portfolio-risk').model_copy(deep=True)
    response.answer_markdown += '\n- Fabricated: **987654.32%**.'
    with pytest.raises(AssertionError): assert_grounded(response)


def test_normal_entrypoint_requires_explicit_weight_approval():
    app = AppTest.from_file('streamlit_app.py', default_timeout=30)
    app._page_hash = calc_hash('ai-copilot')
    app.run()
    assert not app.exception
    assert any('AI Research Copilot' in h.value for h in app.title) or 'AI Research Copilot' in str(app)
    app.button(key='demo_portfolio-risk').click().run()
    assert not app.exception
    before = app.session_state['portfolio_weights'] if 'portfolio_weights' in app.session_state else None
    buttons = [b for b in app.button if b.label == 'Apply proposed change']
    assert buttons, 'Expected a visible, reviewable proposal with an apply button'
    assert (app.session_state['portfolio_weights'] if 'portfolio_weights' in app.session_state else None) == before
    buttons[0].click().run()
    assert app.session_state['portfolio_weights'] == get_demo_response('portfolio-risk').proposed_mutations[0].payload['weights']


def test_live_copilot_and_risk_preview_share_session_provider(monkeypatch):
    from common import data, llm_client

    def mock_provider(api_key, model, base_url='https://api.openai.com/v1'):
        assert api_key == 'fixture-key'
        client = DeterministicMockClient([
            {'name': 'Test shock', 'description': 'A hypothetical loss', 'default_shock': -.1},
        ] if model == 'risk-fixture' else [
            ToolTurn(calls=[ToolCall('sql', 'query_market_sql', {'question_or_sql': 'SELECT 4 AS sample'})]),
            ToolTurn(),
        ])
        client.base_url = base_url
        return client

    monkeypatch.setattr(llm_client, 'OpenAICompatibleClient', mock_provider)

    def prices(symbols, start, end, **kwargs):
        index = pd.bdate_range(end=end, periods=35)
        return pd.DataFrame({ticker: [100 + (i % 4) + i / 10 for i in range(35)] for ticker in symbols}, index=index)

    monkeypatch.setattr(data, 'get_price_data', prices)
    app = AppTest.from_file('streamlit_app.py', default_timeout=30)
    app._page_hash = calc_hash('ai-copilot')
    app.run()
    next(radio for radio in app.radio if radio.label == 'Research mode').set_value('Live BYOK').run()
    app.text_input(key='_ai_api_key_OpenAI').input('fixture-key').run()
    app.text_area(key='_ai_question').input('Run the SQL sample')
    next(button for button in app.button if button.label == 'Ask copilot').click().run()
    assert not app.exception and not app.error
    assert app.session_state['_ai_response'].sql_results[0].rows == [{'sample': 4}]

    app.text_input(key='_ai_model_OpenAI').input('risk-fixture').run()
    app._page_hash = calc_hash('risk-wall')
    app.run()
    next(widget for widget in app.text_input if widget.label == 'Describe a scenario').input('Draft a broad loss.')
    next(button for button in app.button if button.label == 'Preview described scenario').click().run()
    assert not app.exception and not app.error
    assert 'stress_scenario' not in app.session_state
    next(button for button in app.button if button.label == 'Apply scenario to session').click().run()
    assert app.session_state['stress_scenario']['name'] == 'Test shock'
