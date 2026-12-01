"""Offline recordings from synthetic deterministic engine data and cited SEC filings.

Synthetic prices use 300 business-day observations, generated using the deterministic
fixture described by the traces. The SEC excerpts are verbatim official filing text.
Backtest individual ledger rows are omitted; ledger-derived totals are retained.
"""
from dataclasses import dataclass
from common.ai_schemas import AgentResponse

@dataclass(frozen=True)
class DemoScenario:
    id: str
    title: str
    prompt: str

DEMO_SCENARIOS = (
    DemoScenario("portfolio-risk", "Portfolio risk and rebalance", "Compare portfolio risk and a constrained minimum volatility allocation."),
    DemoScenario("sql-repair", "SQL self-repair", "Show synthetic price history with a repaired SQL query."),
    DemoScenario("sec-risk", "SEC risk factors", "Find supply chain and export control risks across holdings."),
    DemoScenario("macro-stress", "2022 Rate Spike + 25% Semis Shock", "Explore a hypothetical 2022 Rate Spike + 25% Semis Shock."),
    DemoScenario("backtest-audit", "Backtest audit", "Audit a cost-aware backtest and walk-forward results."),
)

_RECORDINGS = {'portfolio-risk': {'answer_markdown': '**Synthetic fixture data; illustrative only.**\n'
                                       '- Total return: **9.77%**.\n'
                                       '- Annualized volatility: **1.14%**.\n'
                                       '- Sharpe ratio: **6.89**.\n'
                                       '- Maximum drawdown: **-1.64%**.\n'
                                       '- Historical daily CVaR: **0.13%**.\n'
                                       'Data provenance: Synthetic adjusted prices; generated deterministic '
                                       'fixture; 2023\\-01\\-02; 2024\\-02\\-23.\n'
                                       '- Expected annualized volatility: **1.00%**.\n'
                                       '- Expected Sharpe: **9.10**.\n'
                                       '- AAPL target weight: **8.18%**.\n'
                                       '- MSFT target weight: **11.85%**.\n'
                                       '- GOOGL target weight: **17.71%**.\n'
                                       '- AMZN target weight: **25.83%**.\n'
                                       '- NVDA target weight: **36.44%**.\n'
                                       'Data provenance: Synthetic adjusted prices; generated deterministic '
                                       'fixture; 2023\\-01\\-02; 2024\\-02\\-23.',
                    'tool_traces': [{'tool_name': 'analyze_portfolio',
                                     'arguments': {'tickers': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA'],
                                                   'start_date': '2023-01-02',
                                                   'end_date': '2024-02-23',
                                                   'weights': {'AAPL': 0.2,
                                                               'MSFT': 0.2,
                                                               'GOOGL': 0.2,
                                                               'AMZN': 0.2,
                                                               'NVDA': 0.2},
                                                   'benchmark': None},
                                     'output_summary': {'original_arguments': {'tickers': ['AAPL',
                                                                                           'MSFT',
                                                                                           'GOOGL',
                                                                                           'AMZN',
                                                                                           'NVDA'],
                                                                               'start_date': '2023-01-02',
                                                                               'end_date': '2024-02-23',
                                                                               'weights': {'AAPL': 0.2,
                                                                                           'MSFT': 0.2,
                                                                                           'GOOGL': 0.2,
                                                                                           'AMZN': 0.2,
                                                                                           'NVDA': 0.2},
                                                                               'benchmark': None},
                                                        'final_arguments': {'tickers': ['AAPL',
                                                                                        'MSFT',
                                                                                        'GOOGL',
                                                                                        'AMZN',
                                                                                        'NVDA'],
                                                                            'start_date': '2023-01-02',
                                                                            'end_date': '2024-02-23',
                                                                            'weights': {'AAPL': 0.2,
                                                                                        'MSFT': 0.2,
                                                                                        'GOOGL': 0.2,
                                                                                        'AMZN': 0.2,
                                                                                        'NVDA': 0.2},
                                                                            'benchmark': None},
                                                        'result': {'stats': {'total_return': 0.09769426625832445,
                                                                             'cagr': 0.08506967292863443,
                                                                             'annual_return': 0.07863699777755456,
                                                                             'volatility': 0.011415507734836728,
                                                                             'sharpe': 6.888611492730882,
                                                                             'sortino': 13.641494084174862,
                                                                             'max_drawdown': -0.01639960721472311,
                                                                             'var_95': 0.0008860655173681332,
                                                                             'cvar_95': 0.0012775298609349615,
                                                                             'ewma_var_95': 0.0009063168575067457,
                                                                             'worst_day': -0.001630467406595071},
                                                                   'contributions': {'AAPL': 0.011037592688875941,
                                                                                     'MSFT': 0.015677915638979367,
                                                                                     'GOOGL': 0.01953691998063173,
                                                                                     'AMZN': 0.022025059743816938,
                                                                                     'NVDA': 0.02941677820601954},
                                                                   'benchmark_relative': None,
                                                                   'benchmark_status': 'not requested',
                                                                   'data': {'price_basis': 'Synthetic '
                                                                                           'adjusted prices; '
                                                                                           'generated '
                                                                                           'deterministic '
                                                                                           'fixture',
                                                                            'observed_start': '2023-01-02',
                                                                            'observed_end': '2024-02-23',
                                                                            'observations': 300}}},
                                     'latency_ms': 0.0,
                                     'cache_hit': False,
                                     'repair_attempts': [],
                                     'error': None},
                                    {'tool_name': 'optimize_portfolio',
                                     'arguments': {'tickers': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA'],
                                                   'start_date': '2023-01-02',
                                                   'end_date': '2024-02-23',
                                                   'objective': 'Minimum volatility',
                                                   'max_weight': 0.4},
                                     'output_summary': {'original_arguments': {'tickers': ['AAPL',
                                                                                           'MSFT',
                                                                                           'GOOGL',
                                                                                           'AMZN',
                                                                                           'NVDA'],
                                                                               'start_date': '2023-01-02',
                                                                               'end_date': '2024-02-23',
                                                                               'objective': 'Minimum '
                                                                                            'volatility',
                                                                               'max_weight': 0.4},
                                                        'final_arguments': {'tickers': ['AAPL',
                                                                                        'MSFT',
                                                                                        'GOOGL',
                                                                                        'AMZN',
                                                                                        'NVDA'],
                                                                            'start_date': '2023-01-02',
                                                                            'end_date': '2024-02-23',
                                                                            'objective': 'Minimum volatility',
                                                                            'max_weight': 0.4},
                                                        'result': {'weights': {'AAPL': 0.0818203679470803,
                                                                               'MSFT': 0.1184529757975319,
                                                                               'GOOGL': 0.1770520469064402,
                                                                               'AMZN': 0.2583170576187702,
                                                                               'NVDA': 0.3643575517301774},
                                                                   'method': 'Minimum volatility',
                                                                   'notice': None,
                                                                   'expected_return': 0.09095704510966035,
                                                                   'volatility': 0.009994392856497631,
                                                                   'sharpe': 9.100807464310018,
                                                                   'data': {'price_basis': 'Synthetic '
                                                                                           'adjusted prices; '
                                                                                           'generated '
                                                                                           'deterministic '
                                                                                           'fixture',
                                                                            'observed_start': '2023-01-02',
                                                                            'observed_end': '2024-02-23',
                                                                            'observations': 300}}},
                                     'latency_ms': 0.0,
                                     'cache_hit': False,
                                     'repair_attempts': [],
                                     'error': None}],
                    'sql_results': [],
                    'citations': [{'source_type': 'quant_tool',
                                   'label': 'analyze_portfolio',
                                   'url': None,
                                   'excerpt': 'Values returned by the tool; see the execution trace.',
                                   'filing_date': None},
                                  {'source_type': 'quant_tool',
                                   'label': 'optimize_portfolio',
                                   'url': None,
                                   'excerpt': 'Values returned by the tool; see the execution trace.',
                                   'filing_date': None}],
                    'proposed_mutations': [{'mutation_type': 'weights',
                                            'summary': 'Apply optimized allocation',
                                            'payload': {'weights': {'AAPL': 0.0818203679470803,
                                                                    'MSFT': 0.1184529757975319,
                                                                    'GOOGL': 0.1770520469064402,
                                                                    'AMZN': 0.2583170576187702,
                                                                    'NVDA': 0.3643575517301774}}}],
                    'numeric_grounding': [{'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.total_return',
                                           'value': 0.09769426625832445},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.cagr',
                                           'value': 0.08506967292863443},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.annual_return',
                                           'value': 0.07863699777755456},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.volatility',
                                           'value': 0.011415507734836728},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.sharpe',
                                           'value': 6.888611492730882},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.sortino',
                                           'value': 13.641494084174862},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.max_drawdown',
                                           'value': -0.01639960721472311},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.var_95',
                                           'value': 0.0008860655173681332},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.cvar_95',
                                           'value': 0.0012775298609349615},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.ewma_var_95',
                                           'value': 0.0009063168575067457},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.stats.worst_day',
                                           'value': -0.001630467406595071},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.contributions.AAPL',
                                           'value': 0.011037592688875941},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.contributions.MSFT',
                                           'value': 0.015677915638979367},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.contributions.GOOGL',
                                           'value': 0.01953691998063173},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.contributions.AMZN',
                                           'value': 0.022025059743816938},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.contributions.NVDA',
                                           'value': 0.02941677820601954},
                                          {'tool_name': 'analyze_portfolio',
                                           'path': 'result.data.observations',
                                           'value': 300},
                                          {'tool_name': 'optimize_portfolio',
                                           'path': 'result.weights.AAPL',
                                           'value': 0.0818203679470803},
                                          {'tool_name': 'optimize_portfolio',
                                           'path': 'result.weights.MSFT',
                                           'value': 0.1184529757975319},
                                          {'tool_name': 'optimize_portfolio',
                                           'path': 'result.weights.GOOGL',
                                           'value': 0.1770520469064402},
                                          {'tool_name': 'optimize_portfolio',
                                           'path': 'result.weights.AMZN',
                                           'value': 0.2583170576187702},
                                          {'tool_name': 'optimize_portfolio',
                                           'path': 'result.weights.NVDA',
                                           'value': 0.3643575517301774},
                                          {'tool_name': 'optimize_portfolio',
                                           'path': 'result.expected_return',
                                           'value': 0.09095704510966035},
                                          {'tool_name': 'optimize_portfolio',
                                           'path': 'result.volatility',
                                           'value': 0.009994392856497631},
                                          {'tool_name': 'optimize_portfolio',
                                           'path': 'result.sharpe',
                                           'value': 9.100807464310018},
                                          {'tool_name': 'optimize_portfolio',
                                           'path': 'result.data.observations',
                                           'value': 300}],
                    'total_tokens': 0,
                    'estimated_cost_usd': 0.0,
                    'cost_is_estimated': False,
                    'total_latency_ms': 0.0,
                    'mode': 'demo'},
 'sql-repair': {'answer_markdown': '**Synthetic fixture data.** The query was repaired after DuckDB rejected '
                                   'an unknown column. See the original and repaired SQL in the trace.',
                'tool_traces': [{'tool_name': 'query_market_sql',
                                 'arguments': {'question_or_sql': 'SELECT symbol, closing_price FROM '
                                                                  'v_price_history ORDER BY symbol'},
                                 'output_summary': {'result': {'sql': 'SELECT symbol, close FROM '
                                                                      'v_price_history ORDER BY symbol LIMIT '
                                                                      '500',
                                                               'rows': [{'symbol': 'AAPL', 'close': 100.0},
                                                                        {'symbol': 'AAPL', 'close': 101.0},
                                                                        {'symbol': 'MSFT', 'close': 105.0}],
                                                               'columns': ['symbol', 'close'],
                                                               'row_count': 3,
                                                               'truncated': False,
                                                               'chart_spec': {'chart_type': 'bar',
                                                                              'x': 'symbol',
                                                                              'y': ['close'],
                                                                              'color': None,
                                                                              'title': 'Query results'},
                                                               'repair_attempts': [{'attempt': 1,
                                                                                    'error_type': 'BinderException',
                                                                                    'error_message': 'Binder '
                                                                                                     'Error: '
                                                                                                     'Referenced '
                                                                                                     'column '
                                                                                                     '"closing_price" '
                                                                                                     'not '
                                                                                                     'found '
                                                                                                     'in '
                                                                                                     'FROM '
                                                                                                     'clause!\n'
                                                                                                     'Candidate '
                                                                                                     'bindings: '
                                                                                                     '"close"\n'
                                                                                                     '\n'
                                                                                                     'LINE '
                                                                                                     '1: '
                                                                                                     'SELECT '
                                                                                                     'symbol, '
                                                                                                     'closing_price '
                                                                                                     'FROM '
                                                                                                     'v_price_history '
                                                                                                     'ORDER '
                                                                                                     'BY '
                                                                                                     'symbol '
                                                                                                     'LIMIT...\n'
                                                                                                     '                       '
                                                                                                     '^',
                                                                                    'original_input': 'SELECT '
                                                                                                      'symbol, '
                                                                                                      'closing_price '
                                                                                                      'FROM '
                                                                                                      'v_price_history '
                                                                                                      'ORDER '
                                                                                                      'BY '
                                                                                                      'symbol',
                                                                                    'repaired_input': 'SELECT '
                                                                                                      'symbol, '
                                                                                                      'close '
                                                                                                      'FROM '
                                                                                                      'v_price_history '
                                                                                                      'ORDER '
                                                                                                      'BY '
                                                                                                      'symbol',
                                                                                    'succeeded': True,
                                                                                    'latency_ms': 0.0}]},
                                                    'original_arguments': {'question_or_sql': 'SELECT '
                                                                                              'symbol, '
                                                                                              'closing_price '
                                                                                              'FROM '
                                                                                              'v_price_history '
                                                                                              'ORDER BY '
                                                                                              'symbol'},
                                                    'final_arguments': {'question_or_sql': 'SELECT symbol, '
                                                                                           'close FROM '
                                                                                           'v_price_history '
                                                                                           'ORDER BY symbol '
                                                                                           'LIMIT 500'}},
                                 'latency_ms': 0.0,
                                 'cache_hit': False,
                                 'repair_attempts': [{'attempt': 1,
                                                      'error_type': 'BinderException',
                                                      'error_message': 'Binder Error: Referenced column '
                                                                       '"closing_price" not found in FROM '
                                                                       'clause!\n'
                                                                       'Candidate bindings: "close"\n'
                                                                       '\n'
                                                                       'LINE 1: SELECT symbol, closing_price '
                                                                       'FROM v_price_history ORDER BY symbol '
                                                                       'LIMIT...\n'
                                                                       '                       ^',
                                                      'original_input': 'SELECT symbol, closing_price FROM '
                                                                        'v_price_history ORDER BY symbol',
                                                      'repaired_input': 'SELECT symbol, close FROM '
                                                                        'v_price_history ORDER BY symbol',
                                                      'succeeded': True,
                                                      'latency_ms': 0.0}],
                                 'error': None}],
                'sql_results': [{'sql': 'SELECT symbol, close FROM v_price_history ORDER BY symbol LIMIT 500',
                                 'rows': [{'symbol': 'AAPL', 'close': 100.0},
                                          {'symbol': 'AAPL', 'close': 101.0},
                                          {'symbol': 'MSFT', 'close': 105.0}],
                                 'columns': ['symbol', 'close'],
                                 'row_count': 3,
                                 'truncated': False,
                                 'chart_spec': {'chart_type': 'bar',
                                                'x': 'symbol',
                                                'y': ['close'],
                                                'color': None,
                                                'title': 'Query results'},
                                 'repair_attempts': [{'attempt': 1,
                                                      'error_type': 'BinderException',
                                                      'error_message': 'Binder Error: Referenced column '
                                                                       '"closing_price" not found in FROM '
                                                                       'clause!\n'
                                                                       'Candidate bindings: "close"\n'
                                                                       '\n'
                                                                       'LINE 1: SELECT symbol, closing_price '
                                                                       'FROM v_price_history ORDER BY symbol '
                                                                       'LIMIT...\n'
                                                                       '                       ^',
                                                      'original_input': 'SELECT symbol, closing_price FROM '
                                                                        'v_price_history ORDER BY symbol',
                                                      'repaired_input': 'SELECT symbol, close FROM '
                                                                        'v_price_history ORDER BY symbol',
                                                      'succeeded': True,
                                                      'latency_ms': 0.0}]}],
                'citations': [{'source_type': 'sql_query',
                               'label': 'Synthetic price history',
                               'url': None,
                               'excerpt': 'Query over the synthetic fixture.',
                               'filing_date': None}],
                'proposed_mutations': [],
                'numeric_grounding': [{'tool_name': 'query_market_sql',
                                       'path': 'result.rows[0].close',
                                       'value': 100.0},
                                      {'tool_name': 'query_market_sql',
                                       'path': 'result.rows[1].close',
                                       'value': 101.0},
                                      {'tool_name': 'query_market_sql',
                                       'path': 'result.rows[2].close',
                                       'value': 105.0},
                                      {'tool_name': 'query_market_sql',
                                       'path': 'result.row_count',
                                       'value': 3},
                                      {'tool_name': 'query_market_sql',
                                       'path': 'result.repair_attempts[0].attempt',
                                       'value': 1},
                                      {'tool_name': 'query_market_sql',
                                       'path': 'result.repair_attempts[0].latency_ms',
                                       'value': 0.0}],
                'total_tokens': 0,
                'estimated_cost_usd': 0.0,
                'cost_is_estimated': False,
                'total_latency_ms': 0.0,
                'mode': 'demo'},
 'sec-risk': {'answer_markdown': 'Relevant verbatim filing excerpts and source links are available in the '
                                 'citations.',
              'tool_traces': [{'tool_name': 'search_sec_filings',
                               'arguments': {'tickers': ['AAPL', 'NVDA'],
                                             'query': 'supply chain and export controls',
                                             'top_k': 2},
                               'output_summary': {'result': {'citations': [{'source_type': 'sec_filing',
                                                                            'label': 'Apple annual report',
                                                                            'url': 'https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm',
                                                                            'excerpt': 'For example, global '
                                                                                       'supply chains can be '
                                                                                       'highly concentrated '
                                                                                       'and geopolitical '
                                                                                       'tensions or conflict '
                                                                                       'could result in '
                                                                                       'significant '
                                                                                       'disruptions.',
                                                                            'filing_date': '2024-11-01'},
                                                                           {'source_type': 'sec_filing',
                                                                            'label': 'NVIDIA annual report',
                                                                            'url': 'https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm',
                                                                            'excerpt': 'Repeated changes in '
                                                                                       'the export control '
                                                                                       'rules are likely to '
                                                                                       'impose compliance '
                                                                                       'burdens on our '
                                                                                       'business and our '
                                                                                       'customers, '
                                                                                       'negatively and '
                                                                                       'materially impacting '
                                                                                       'our business.',
                                                                            'filing_date': '2025-02-26'}]},
                                                  'provenance': 'Verbatim excerpts from the cited SEC '
                                                                'filings; pre-recorded.'},
                               'latency_ms': 0.0,
                               'cache_hit': False,
                               'repair_attempts': [],
                               'error': None}],
              'sql_results': [],
              'citations': [{'source_type': 'sec_filing',
                             'label': 'Apple annual report',
                             'url': 'https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm',
                             'excerpt': 'For example, global supply chains can be highly concentrated and '
                                        'geopolitical tensions or conflict could result in significant '
                                        'disruptions.',
                             'filing_date': '2024-11-01'},
                            {'source_type': 'sec_filing',
                             'label': 'NVIDIA annual report',
                             'url': 'https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm',
                             'excerpt': 'Repeated changes in the export control rules are likely to impose '
                                        'compliance burdens on our business and our customers, negatively '
                                        'and materially impacting our business.',
                             'filing_date': '2025-02-26'}],
              'proposed_mutations': [],
              'numeric_grounding': [],
              'total_tokens': 0,
              'estimated_cost_usd': 0.0,
              'cost_is_estimated': False,
              'total_latency_ms': 0.0,
              'mode': 'demo'},
 'macro-stress': {'answer_markdown': '**Synthetic fixture data; illustrative only.**\n'
                                     'This hypothetical scenario is not a reconstruction of historical '
                                     'returns.\n'
                                     '- Immediate scenario return: **-13.00%**.\n'
                                     '- Before historical daily CVaR: **0.13%**.\n'
                                     '- Before annualized volatility: **1.14%**.\n'
                                     '- After historical daily CVaR: **0.24%**.\n'
                                     '- After annualized volatility: **1.94%**.\n'
                                     'Data provenance: Synthetic adjusted prices; generated deterministic '
                                     'fixture; 2023\\-01\\-02; 2024\\-02\\-23.',
                  'tool_traces': [{'tool_name': 'run_macro_stress',
                                   'arguments': {'tickers': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA'],
                                                 'weights': {'AAPL': 0.2,
                                                             'MSFT': 0.2,
                                                             'GOOGL': 0.2,
                                                             'AMZN': 0.2,
                                                             'NVDA': 0.2},
                                                 'scenario': {'name': '2022 rate spike and semiconductor '
                                                                      'shock',
                                                              'description': 'Synthetic illustration',
                                                              'asset_shocks': {'NVDA': -0.25},
                                                              'default_shock': -0.1,
                                                              'correlation_shift': 0.2,
                                                              'volatility_multiplier': 1.3},
                                                 'start_date': '2023-01-02',
                                                 'end_date': '2024-02-23'},
                                   'output_summary': {'original_arguments': {'tickers': ['AAPL',
                                                                                         'MSFT',
                                                                                         'GOOGL',
                                                                                         'AMZN',
                                                                                         'NVDA'],
                                                                             'start_date': '2023-01-02',
                                                                             'end_date': '2024-02-23',
                                                                             'weights': {'AAPL': 0.2,
                                                                                         'MSFT': 0.2,
                                                                                         'GOOGL': 0.2,
                                                                                         'AMZN': 0.2,
                                                                                         'NVDA': 0.2},
                                                                             'scenario': {'name': '2022 rate '
                                                                                                  'spike and '
                                                                                                  'semiconductor '
                                                                                                  'shock',
                                                                                          'description': 'Synthetic '
                                                                                                         'illustration',
                                                                                          'asset_shocks': {'NVDA': -0.25},
                                                                                          'default_shock': -0.1,
                                                                                          'correlation_shift': 0.2,
                                                                                          'volatility_multiplier': 1.3}},
                                                      'final_arguments': {'tickers': ['AAPL',
                                                                                      'MSFT',
                                                                                      'GOOGL',
                                                                                      'AMZN',
                                                                                      'NVDA'],
                                                                          'weights': {'AAPL': 0.2,
                                                                                      'MSFT': 0.2,
                                                                                      'GOOGL': 0.2,
                                                                                      'AMZN': 0.2,
                                                                                      'NVDA': 0.2},
                                                                          'scenario': {'name': '2022 rate '
                                                                                               'spike and '
                                                                                               'semiconductor '
                                                                                               'shock',
                                                                                       'description': 'Synthetic '
                                                                                                      'illustration',
                                                                                       'asset_shocks': {'NVDA': -0.25},
                                                                                       'default_shock': -0.1,
                                                                                       'correlation_shift': 0.2,
                                                                                       'volatility_multiplier': 1.3},
                                                                          'start_date': '2023-01-02',
                                                                          'end_date': '2024-02-23'},
                                                      'result': {'stress': {'scenario': {'name': '2022 rate '
                                                                                                 'spike and '
                                                                                                 'semiconductor '
                                                                                                 'shock',
                                                                                         'description': 'Synthetic '
                                                                                                        'illustration',
                                                                                         'asset_shocks': {'NVDA': -0.25},
                                                                                         'default_shock': -0.1,
                                                                                         'correlation_shift': 0.2,
                                                                                         'volatility_multiplier': 1.3},
                                                                            'immediate_shock_return': -0.13,
                                                                            'before': {'annualized_volatility': 0.011415507734836726,
                                                                                       'parametric_var_95': 0.0008707781167232844,
                                                                                       'parametric_cvar_95': 0.0011712645789089316,
                                                                                       'historical_var_95': 0.0008860655173681333,
                                                                                       'historical_cvar_95': 0.0012775298609349615},
                                                                            'after': {'annualized_volatility': 0.01940420186327794,
                                                                                      'parametric_var_95': 0.0016985349594784162,
                                                                                      'parametric_cvar_95': 0.0022093050544115546,
                                                                                      'historical_var_95': 0.0017266535721960443,
                                                                                      'historical_cvar_95': 0.002404384129930187},
                                                                            'methodology': 'Fractional '
                                                                                           'one-day loss '
                                                                                           'VaR/CVaR; normal '
                                                                                           'parametric and '
                                                                                           'empirical 5% '
                                                                                           'tail. Volatility '
                                                                                           'and covariance '
                                                                                           'contributions '
                                                                                           'annualized at '
                                                                                           '252 days. '
                                                                                           'Immediate shock '
                                                                                           'excluded from '
                                                                                           'daily '
                                                                                           'distribution. '
                                                                                           'Historical '
                                                                                           'centered returns '
                                                                                           'whitened/recolored '
                                                                                           'with PSD '
                                                                                           'pseudoinverse; '
                                                                                           'singular '
                                                                                           'directions '
                                                                                           'cannot be '
                                                                                           'invented. '
                                                                                           'Covariance is '
                                                                                           'daily and '
                                                                                           'eigenvalues '
                                                                                           'floored at '
                                                                                           'zero.'},
                                                                 'data': {'price_basis': 'Synthetic adjusted '
                                                                                         'prices; generated '
                                                                                         'deterministic '
                                                                                         'fixture',
                                                                          'observed_start': '2023-01-02',
                                                                          'observed_end': '2024-02-23',
                                                                          'observations': 300}}},
                                   'latency_ms': 0.0,
                                   'cache_hit': False,
                                   'repair_attempts': [],
                                   'error': None}],
                  'sql_results': [],
                  'citations': [{'source_type': 'quant_tool',
                                 'label': 'run_macro_stress',
                                 'url': None,
                                 'excerpt': 'Values returned by the tool; see the execution trace.',
                                 'filing_date': None}],
                  'proposed_mutations': [{'mutation_type': 'stress_scenario',
                                          'summary': 'Apply the evaluated stress scenario',
                                          'payload': {'name': '2022 rate spike and semiconductor shock',
                                                      'description': 'Synthetic illustration',
                                                      'asset_shocks': {'NVDA': -0.25},
                                                      'default_shock': -0.1,
                                                      'correlation_shift': 0.2,
                                                      'volatility_multiplier': 1.3}}],
                  'numeric_grounding': [{'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.scenario.asset_shocks.NVDA',
                                         'value': -0.25},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.scenario.default_shock',
                                         'value': -0.1},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.scenario.correlation_shift',
                                         'value': 0.2},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.scenario.volatility_multiplier',
                                         'value': 1.3},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.immediate_shock_return',
                                         'value': -0.13},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.before.annualized_volatility',
                                         'value': 0.011415507734836726},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.before.parametric_var_95',
                                         'value': 0.0008707781167232844},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.before.parametric_cvar_95',
                                         'value': 0.0011712645789089316},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.before.historical_var_95',
                                         'value': 0.0008860655173681333},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.before.historical_cvar_95',
                                         'value': 0.0012775298609349615},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.after.annualized_volatility',
                                         'value': 0.01940420186327794},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.after.parametric_var_95',
                                         'value': 0.0016985349594784162},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.after.parametric_cvar_95',
                                         'value': 0.0022093050544115546},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.after.historical_var_95',
                                         'value': 0.0017266535721960443},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.stress.after.historical_cvar_95',
                                         'value': 0.002404384129930187},
                                        {'tool_name': 'run_macro_stress',
                                         'path': 'result.data.observations',
                                         'value': 300}],
                  'total_tokens': 0,
                  'estimated_cost_usd': 0.0,
                  'cost_is_estimated': False,
                  'total_latency_ms': 0.0,
                  'mode': 'demo'},
 'backtest-audit': {'answer_markdown': '**Synthetic fixture data; illustrative only.**\n'
                                       '- Backtest return: **9.52%**.\n'
                                       '- Final value: **$10,952.31**.\n'
                                       '- Total trading costs: **$6.85**.\n'
                                       '- Commissions: **$1.14**.\n'
                                       '- Slippage: **$5.71**.\n'
                                       '- Mean in-sample Sharpe: **14.38**.\n'
                                       '- Mean out-of-sample Sharpe: **7.11**.\n'
                                       '- Sharpe degradation: **7.27**.\n'
                                       'Data provenance: Synthetic adjusted prices; generated deterministic '
                                       'fixture; 2023\\-01\\-02; 2024\\-02\\-23.\n'
                                       '- Trading costs as a share of initial capital: **0.07%** (ledger '
                                       'costs divided by the starting capital).',
                    'tool_traces': [{'tool_name': 'run_backtest',
                                     'arguments': {'tickers': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA'],
                                                   'start_date': '2023-01-02',
                                                   'end_date': '2024-02-23',
                                                   'strategy': 'Periodic rebalance',
                                                   'rebalance_freq': 'Monthly',
                                                   'commission_bps': 1.0,
                                                   'slippage_bps': 5.0,
                                                   'cash_rate': 0.0,
                                                   'weights': {'AAPL': 0.2,
                                                               'MSFT': 0.2,
                                                               'GOOGL': 0.2,
                                                               'AMZN': 0.2,
                                                               'NVDA': 0.2},
                                                   'initial_capital': 10000.0,
                                                   'lookback': 63,
                                                   'top_n': 2,
                                                   'include_walk_forward': True},
                                     'output_summary': {'original_arguments': {'tickers': ['AAPL',
                                                                                           'MSFT',
                                                                                           'GOOGL',
                                                                                           'AMZN',
                                                                                           'NVDA'],
                                                                               'start_date': '2023-01-02',
                                                                               'end_date': '2024-02-23',
                                                                               'strategy': 'Periodic '
                                                                                           'rebalance',
                                                                               'rebalance_freq': 'Monthly',
                                                                               'commission_bps': 1.0,
                                                                               'slippage_bps': 5.0,
                                                                               'cash_rate': 0.0,
                                                                               'weights': {'AAPL': 0.2,
                                                                                           'MSFT': 0.2,
                                                                                           'GOOGL': 0.2,
                                                                                           'AMZN': 0.2,
                                                                                           'NVDA': 0.2},
                                                                               'include_walk_forward': True},
                                                        'final_arguments': {'tickers': ['AAPL',
                                                                                        'MSFT',
                                                                                        'GOOGL',
                                                                                        'AMZN',
                                                                                        'NVDA'],
                                                                            'start_date': '2023-01-02',
                                                                            'end_date': '2024-02-23',
                                                                            'strategy': 'Periodic rebalance',
                                                                            'rebalance_freq': 'Monthly',
                                                                            'commission_bps': 1.0,
                                                                            'slippage_bps': 5.0,
                                                                            'cash_rate': 0.0,
                                                                            'weights': {'AAPL': 0.2,
                                                                                        'MSFT': 0.2,
                                                                                        'GOOGL': 0.2,
                                                                                        'AMZN': 0.2,
                                                                                        'NVDA': 0.2},
                                                                            'initial_capital': 10000.0,
                                                                            'lookback': 63,
                                                                            'top_n': 2,
                                                                            'include_walk_forward': True},
                                                        'result': {'stats': {'total_return': 0.09523071541636163,
                                                                             'cagr': 0.08293637036571844,
                                                                             'annual_return': 0.07674116768470639,
                                                                             'volatility': 0.011273115093124049,
                                                                             'sharpe': 6.807450030516772,
                                                                             'sortino': 13.296073572569641,
                                                                             'max_drawdown': -0.01637715581484145,
                                                                             'var_95': 0.0008861212521201756,
                                                                             'cvar_95': 0.0012760874911588469,
                                                                             'ewma_var_95': 0.0009042286743813855,
                                                                             'worst_day': -0.0016233742147997443,
                                                                             'final_value': 10952.30715416362,
                                                                             'total_cost': 6.846794814140793,
                                                                             'executions': 70,
                                                                             'average_exposure': 0.9966666666666664,
                                                                             'cost_fraction_of_initial_capital': 0.0006846794814140793},
                                                                   'audit': {'total_commission': 1.1411324690234657,
                                                                             'total_slippage': 5.705662345117329,
                                                                             'turnover_ratio': 1.090968539785015,
                                                                             'turnover_denominator': 10459.810960711442,
                                                                             'realized_closing_pnl': 38.93102583337549,
                                                                             'top_3_trade_pnl_concentration': 0.39669722405811303,
                                                                             'open_positions': {'AAPL': {'units': 20.526696035425623,
                                                                                                         'cost_basis_including_entry_fees': 2070.223440433546,
                                                                                                         'unrealized_pnl': 101.42747996292292},
                                                                                                'MSFT': {'units': 20.165281815100723,
                                                                                                         'cost_basis_including_entry_fees': 2033.8222041150773,
                                                                                                         'unrealized_pnl': 147.34415947533512},
                                                                                                'GOOGL': {'units': 20.03521057192604,
                                                                                                          'cost_basis_including_entry_fees': 2025.3948696762275,
                                                                                                          'unrealized_pnl': 181.88217740498544},
                                                                                                'AMZN': {'units': 19.391965794464138,
                                                                                                         'cost_basis_including_entry_fees': 1954.5541312076066,
                                                                                                         'unrealized_pnl': 208.6026375094707},
                                                                                                'NVDA': {'units': 19.308741339524744,
                                                                                                         'cost_basis_including_entry_fees': 1954.9363804010043,
                                                                                                         'unrealized_pnl': 274.11967397743433}},
                                                                             'walk_forward': {'mode': 'walk_forward',
                                                                                              'mean_in_sample_sharpe': 14.378043381016672,
                                                                                              'mean_out_of_sample_sharpe': 7.111607706306927,
                                                                                              'sharpe_degradation': 7.266435674709745},
                                                                             'methodology': 'Costs are '
                                                                                            'ledger sums; '
                                                                                            'turnover is '
                                                                                            'gross absolute '
                                                                                            'traded notional '
                                                                                            '/ mean daily '
                                                                                            'pre-trade '
                                                                                            'equity. '
                                                                                            'Closing-fill '
                                                                                            'P&L uses FIFO '
                                                                                            'entry basis '
                                                                                            'including entry '
                                                                                            'fees and '
                                                                                            'subtracts exit '
                                                                                            'fees. Top-three '
                                                                                            'concentration '
                                                                                            'is their share '
                                                                                            'of absolute '
                                                                                            'realized '
                                                                                            'closing-fill '
                                                                                            'P&L; open marks '
                                                                                            'exclude exit '
                                                                                            'costs and cash '
                                                                                            'interest. '
                                                                                            'Walk-forward '
                                                                                            'training Sharpe '
                                                                                            'assumes daily '
                                                                                            'fixed-weight '
                                                                                            'rebalancing '
                                                                                            'without costs; '
                                                                                            'out-of-sample '
                                                                                            'uses actual '
                                                                                            'equity '
                                                                                            'including '
                                                                                            'costs. '
                                                                                            'Fixed-strategy '
                                                                                            'holdout is not '
                                                                                            'walk-forward '
                                                                                            'fitting.'},
                                                                   'data': {'price_basis': 'Synthetic '
                                                                                           'adjusted prices; '
                                                                                           'generated '
                                                                                           'deterministic '
                                                                                           'fixture',
                                                                            'observed_start': '2023-01-02',
                                                                            'observed_end': '2024-02-23',
                                                                            'observations': 300}}},
                                     'latency_ms': 0.0,
                                     'cache_hit': False,
                                     'repair_attempts': [],
                                     'error': None}],
                    'sql_results': [],
                    'citations': [{'source_type': 'quant_tool',
                                   'label': 'run_backtest',
                                   'url': None,
                                   'excerpt': 'Values returned by the tool; see the execution trace.',
                                   'filing_date': None}],
                    'proposed_mutations': [{'mutation_type': 'backtest_config',
                                            'summary': 'Apply the evaluated backtest configuration',
                                            'payload': {'strategy': 'Periodic rebalance',
                                                        'frequency': 'Monthly',
                                                        'lookback': 63,
                                                        'top_n': 2,
                                                        'initial_capital': 10000.0,
                                                        'commission_bps': 1.0,
                                                        'slippage_bps': 5.0,
                                                        'cash_rate': 0.0}}],
                    'numeric_grounding': [{'tool_name': 'run_backtest',
                                           'path': 'result.stats.total_return',
                                           'value': 0.09523071541636163},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.cagr',
                                           'value': 0.08293637036571844},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.annual_return',
                                           'value': 0.07674116768470639},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.volatility',
                                           'value': 0.011273115093124049},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.sharpe',
                                           'value': 6.807450030516772},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.sortino',
                                           'value': 13.296073572569641},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.max_drawdown',
                                           'value': -0.01637715581484145},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.var_95',
                                           'value': 0.0008861212521201756},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.cvar_95',
                                           'value': 0.0012760874911588469},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.ewma_var_95',
                                           'value': 0.0009042286743813855},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.worst_day',
                                           'value': -0.0016233742147997443},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.final_value',
                                           'value': 10952.30715416362},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.total_cost',
                                           'value': 6.846794814140793},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.executions',
                                           'value': 70},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.average_exposure',
                                           'value': 0.9966666666666664},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.stats.cost_fraction_of_initial_capital',
                                           'value': 0.0006846794814140793},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.total_commission',
                                           'value': 1.1411324690234657},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.total_slippage',
                                           'value': 5.705662345117329},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.turnover_ratio',
                                           'value': 1.090968539785015},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.turnover_denominator',
                                           'value': 10459.810960711442},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.realized_closing_pnl',
                                           'value': 38.93102583337549},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.top_3_trade_pnl_concentration',
                                           'value': 0.39669722405811303},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.AAPL.units',
                                           'value': 20.526696035425623},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.AAPL.cost_basis_including_entry_fees',
                                           'value': 2070.223440433546},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.AAPL.unrealized_pnl',
                                           'value': 101.42747996292292},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.MSFT.units',
                                           'value': 20.165281815100723},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.MSFT.cost_basis_including_entry_fees',
                                           'value': 2033.8222041150773},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.MSFT.unrealized_pnl',
                                           'value': 147.34415947533512},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.GOOGL.units',
                                           'value': 20.03521057192604},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.GOOGL.cost_basis_including_entry_fees',
                                           'value': 2025.3948696762275},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.GOOGL.unrealized_pnl',
                                           'value': 181.88217740498544},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.AMZN.units',
                                           'value': 19.391965794464138},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.AMZN.cost_basis_including_entry_fees',
                                           'value': 1954.5541312076066},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.AMZN.unrealized_pnl',
                                           'value': 208.6026375094707},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.NVDA.units',
                                           'value': 19.308741339524744},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.NVDA.cost_basis_including_entry_fees',
                                           'value': 1954.9363804010043},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.open_positions.NVDA.unrealized_pnl',
                                           'value': 274.11967397743433},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.walk_forward.mean_in_sample_sharpe',
                                           'value': 14.378043381016672},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.walk_forward.mean_out_of_sample_sharpe',
                                           'value': 7.111607706306927},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.audit.walk_forward.sharpe_degradation',
                                           'value': 7.266435674709745},
                                          {'tool_name': 'run_backtest',
                                           'path': 'result.data.observations',
                                           'value': 300}],
                    'total_tokens': 0,
                    'estimated_cost_usd': 0.0,
                    'cost_is_estimated': False,
                    'total_latency_ms': 0.0,
                    'mode': 'demo'}}

def get_demo_response(scenario_id: str) -> AgentResponse:
    """Return an independent validated copy of a recording."""
    return AgentResponse.model_validate(_RECORDINGS[scenario_id], strict=True)
