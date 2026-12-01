import pandas as pd
import pytest
import duckdb
from common.llm_client import DeterministicMockClient
from common.text_to_sql import SQLSecurityError, SEMANTIC_VIEW_DDL, query_market_sql, validate_readonly_sql

@pytest.mark.parametrize('sql', [
    'DROP TABLE v_price_history', 'SELECT 1; DROP TABLE x', 'ATTACH DATABASE \'x\'',
    'COPY (SELECT 1) TO \'x\'', 'PRAGMA version', "SELECT * FROM read_csv_auto('x')",
    'SELECT * FROM information_schema.tables', 'SELECT * FROM unknown',
    'SELECT * FROM main.v_price_history', 'SELECT current_setting(\'home_directory\')',
    'WITH a AS (SELECT * FROM unknown) SELECT * FROM a',
])
def test_security(sql):
    with pytest.raises(SQLSecurityError):
        validate_readonly_sql(sql)

def test_cte_and_limits():
    assert 'LIMIT 7' in validate_readonly_sql('WITH x AS (SELECT * FROM v_price_history) SELECT * FROM x', 7)
    assert 'LIMIT 7' in validate_readonly_sql('SELECT 1 LIMIT 800', 7)
    assert 'LIMIT 2' in validate_readonly_sql('SELECT 1 LIMIT 2', 7)

def test_isolation_and_truncation():
    frames = {'v_price_history': pd.DataFrame({'symbol': ['A', 'B', 'C'], 'date': pd.to_datetime(['2020-01-01'] * 3), 'close': [1., 2., 3.]})}
    result = query_market_sql('SELECT symbol FROM v_price_history ORDER BY symbol', session_frames=frames, index_db_path=None, max_rows=2)
    assert result.rows == [{'symbol': 'A'}, {'symbol': 'B'}]
    assert result.truncated and result.row_count == 2
    assert query_market_sql('SELECT * FROM v_price_history', index_db_path=None).rows == []

def test_real_binder_repair():
    client = DeterministicMockClient([{'sql': 'SELECT symbol FROM v_price_history'}])
    result = query_market_sql('SELECT ticker FROM v_price_history', llm_client=client, index_db_path=None)
    assert result.repair_attempts[0].error_type == 'BinderException'
    assert result.repair_attempts[0].original_input == 'SELECT ticker FROM v_price_history'
    assert result.repair_attempts[0].repaired_input == 'SELECT symbol FROM v_price_history'
    assert result.repair_attempts[0].succeeded

def test_security_failure_is_not_repaired():
    client = DeterministicMockClient([{'sql': 'SELECT 1'}])
    with pytest.raises(SQLSecurityError):
        query_market_sql('SELECT * FROM read_csv_auto(\'x\')', llm_client=client, index_db_path=None)
    assert len(client.responses) == 1

def test_natural_language_and_provenance():
    result = query_market_sql('Count prices', llm_client=DeterministicMockClient([{'sql': 'SELECT count(*) AS n FROM v_price_history'}]), index_db_path=None)
    assert result.rows == [{'n': 0}]
    assert 'not official S&P 500 membership' in SEMANTIC_VIEW_DDL
    with pytest.raises(ValueError):
        query_market_sql('Count prices', index_db_path=None)

def test_market_source_and_snapshot(tmp_path):
    db = tmp_path / 'market.db'
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE market_data(date DATE, symbol VARCHAR, close_price DOUBLE)")
    con.execute("INSERT INTO market_data VALUES ('2024-01-01', 'ABC', 12.5)")
    con.close()
    (tmp_path / 'largest-companies-in-the-usa-by-market-cap.csv').write_text(
        'Rank,Name,Symbol,marketcap,price (INR),country\n1,Example,ABC,100,10,USA\n')
    result = query_market_sql('SELECT date, symbol, close FROM v_price_history', db_path=db, index_db_path=None)
    assert result.rows[0]['close'] == 12.5
    assert result.chart_spec.chart_type == 'line' and result.chart_spec.color == 'symbol'
    result = query_market_sql('SELECT company, market_cap_inr FROM v_us_company_snapshot', db_path=db, index_db_path=None)
    assert result.rows == [{'company': 'Example', 'market_cap_inr': 100.0}]
    assert result.chart_spec.chart_type == 'bar'

def test_frame_projection_and_ledger_mapping():
    ledger = pd.DataFrame({'Signal date': ['2024-01-01'], 'Execution date': ['2024-01-02'],
                           'Asset': ['ABC'], 'Side': ['BUY'], 'Units': [1], 'Notional': [10],
                           'Reason': ['rebalance'], 'secret': ['private']})
    result = query_market_sql('-- comment\nSELECT * FROM v_trade_ledger', session_frames={'v_trade_ledger': ledger}, index_db_path=None)
    assert 'secret' not in result.columns
    assert result.rows[0]['symbol'] == 'ABC' and result.rows[0]['notional'] == 10
    assert result.rows[0]['reason'] == 'rebalance'

def test_parser_repair():
    result = query_market_sql('SELECT ( FROM v_price_history', index_db_path=None,
                              llm_client=DeterministicMockClient([{'sql': 'SELECT symbol FROM v_price_history'}]))
    assert result.repair_attempts[0].error_type == 'ParserException'
