import pytest
from common.ai_cache import AICache
from common.agent import PortfolioCopilotAgent
from common.demo_traces import DEMO_SCENARIOS, get_demo_response
from common.llm_client import DeterministicMockClient, ToolCall, ToolTurn
from common.tools import get_tool_registry


def test_model_prose_cannot_supply_numbers_and_sql_grounding():
    client = DeterministicMockClient([ToolTurn(calls=[ToolCall('1', 'query_market_sql', {'question_or_sql': 'SELECT 42 AS answer'})]), ToolTurn(text='Made up: 999%')])
    answer = PortfolioCopilotAgent(client, get_tool_registry(), None).run('query')
    assert '999' not in answer.answer_markdown
    assert answer.sql_results[0].rows[0]['answer'] == 42
    assert any(item['value'] == 42 and item['path'] == 'result.rows[0].answer' for item in answer.numeric_grounding)
    assert answer.sql_results[0].rows == [{'answer': 42}]


def test_default_cache_does_not_reuse_session_data():
    cache = AICache()
    try:
        def client(): return DeterministicMockClient([ToolTurn(calls=[ToolCall('1', 'query_market_sql', {'question_or_sql': 'SELECT 1 AS n'})]), ToolTurn()])
        agent = PortfolioCopilotAgent(client(), get_tool_registry(), cache)
        assert not agent.run('query').tool_traces[0].cache_hit
    finally: cache.close()


def test_recordings_are_fresh_and_repair_is_real():
    assert {x.id for x in DEMO_SCENARIOS} == {'portfolio-risk', 'sql-repair', 'sec-risk', 'macro-stress', 'backtest-audit'}
    for scenario in DEMO_SCENARIOS:
        first = get_demo_response(scenario.id)
        assert first.mode == 'demo' and first.tool_traces
        first.tool_traces.clear()
        assert get_demo_response(scenario.id).tool_traces
    sql = get_demo_response('sql-repair').sql_results[0]
    assert sql.repair_attempts[0].error_type == 'BinderException'
    assert sql.repair_attempts[0].succeeded and sql.chart_spec
    assert len(get_demo_response('sec-risk').citations) == 2


def test_validation_repair_is_visible():
    args = {'tickers': ['AAPL', 'MSFT'], 'start_date': '2024-01-01', 'end_date': '2024-01-02', 'objective': 'Equal weight', 'max_weight': .4}
    repaired = dict(args, max_weight=.5)
    # Invalid constraints fail before any network access; stop after demonstrating a repaired call.
    class Tool:
        name='optimize_portfolio'; description='test'; schema={}
        def invoke(self, value):
            from common.tools import ConstraintValidationError
            if value['max_weight'] < .5: raise ConstraintValidationError('infeasible')
            return {'arguments':value, 'result':{'weights':{'AAPL':.5,'MSFT':.5}}}
    client = DeterministicMockClient([ToolTurn(calls=[ToolCall('1', 'optimize_portfolio', args)]), {'arguments':repaired}, ToolTurn()])
    response = PortfolioCopilotAgent(client, {'optimize_portfolio':Tool()}, None).run('optimize')
    trace = response.tool_traces[0]
    assert trace.repair_attempts[0].succeeded
    assert trace.output_summary['original_arguments'] == args
    assert trace.arguments == repaired
    assert '40.00%' in response.answer_markdown and '50.00%' in response.answer_markdown
    assert response.proposed_mutations[0].payload == {'weights':{'AAPL':.5,'MSFT':.5}}


def test_network_failure_is_not_repaired():
    class Tool:
        name='analyze_portfolio'; description='test'; schema={}
        calls=0
        def invoke(self, value):
            self.calls += 1
            raise TimeoutError('unavailable')
    tool=Tool()
    client=DeterministicMockClient([ToolTurn(calls=[ToolCall('1', tool.name, {})]), ToolTurn()])
    answer=PortfolioCopilotAgent(client, {tool.name:tool}, None).run('risk')
    assert tool.calls == 1 and not answer.tool_traces[0].repair_attempts
    assert 'TimeoutError' in answer.tool_traces[0].error


def test_token_cost_is_per_run_and_unknown_price_is_distinguished():
    client=DeterministicMockClient([ToolTurn(prompt_tokens=100, completion_tokens=20), ToolTurn(prompt_tokens=10, completion_tokens=5)])
    client.model='gpt-5.4-mini'
    client.base_url='https://api.openai.com/v1'
    agent=PortfolioCopilotAgent(client, {}, None)
    first=agent.run('first'); second=agent.run('second')
    assert first.total_tokens == 120
    assert first.estimated_cost_usd == pytest.approx((100*.75+20*4.5)/1_000_000)
    assert second.total_tokens == 15 and second.cost_is_estimated
    client.model='unknown'
    client.responses.append(ToolTurn())
    assert not agent.run('unknown').cost_is_estimated


def test_repair_rejects_date_and_ticker_changes():
    from common.tools import ConstraintValidationError
    class Tool:
        name='optimize_portfolio'; description='test'; schema={}
        def invoke(self, value): raise ConstraintValidationError('infeasible')
    args={'tickers':['AAPL'], 'start_date':'2024-01-01', 'max_weight':.2}
    for update in ({'tickers':['MSFT']},{'start_date':'2023-01-01'}):
        candidate=dict(args, **update)
        client=DeterministicMockClient([ToolTurn(calls=[ToolCall('1','optimize_portfolio',args)]), {'arguments':candidate}, ToolTurn()])
        response=PortfolioCopilotAgent(client, {'optimize_portfolio':Tool()}, None).run('risk')
        trace=response.tool_traces[0]
        assert trace.error == 'SemanticRepairRejected: Repair changed protected inputs'
        assert trace.output_summary['candidate_arguments'] == candidate
        assert trace.repair_attempts[0].succeeded is False


def test_batched_calls_are_bounded():
    class Tool:
        name='example'; description='test'; schema={}; count=0
        def invoke(self, value): self.count+=1; return {'arguments':value, 'result':{}}
    tool=Tool()
    client=DeterministicMockClient([ToolTurn(calls=[ToolCall(str(i),'example',{}) for i in range(5)])])
    answer=PortfolioCopilotAgent(client, {'example':tool}, None, max_tool_turns=2).run('test')
    assert tool.count == len(answer.tool_traces) == 2


def test_untrusted_endpoint_does_not_receive_official_price():
    client=DeterministicMockClient([ToolTurn(prompt_tokens=100)])
    client.model='gpt-5.4-mini'; client.base_url='https://other.example/v1'
    response=PortfolioCopilotAgent(client, {}, None).run('test')
    assert not response.cost_is_estimated


def test_demo_findings_use_grounded_formatted_metrics():
    response=get_demo_response('portfolio-risk')
    raw=response.tool_traces[0].output_summary['result']['stats']['total_return']
    assert f'{raw*100:.2f}%' in response.answer_markdown
    assert any(n['value']==raw and n['path']=='result.stats.total_return' for n in response.numeric_grounding)
    assert 'Synthetic' in response.answer_markdown
    assert 'hypothetical' in get_demo_response('macro-stress').answer_markdown
