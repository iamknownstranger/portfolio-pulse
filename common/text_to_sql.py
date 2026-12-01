"""Isolated, read-only SQL over a small set of curated market views."""
import datetime
import decimal
import math
import re
from collections import Counter
from pathlib import Path
from threading import Timer

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.tokens import TokenType
from pydantic import Field

from common.ai_schemas import ChartSpec, StrictModel, SqlQueryResult
from common.repair import run_with_bounded_repair

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
MARKET_DB = DATA_DIR / 'market_data.db'
INDEX_DB = DATA_DIR / 'market_cap_data.db'
SCHEMAS = {
    'v_sp500_membership': {'symbol': 'VARCHAR', 'date': 'DATE', 'market_cap': 'DOUBLE'},
    'v_price_history': {'symbol': 'VARCHAR', 'date': 'DATE', 'close': 'DOUBLE'},
    'v_trade_ledger': {'signal_date': 'DATE', 'execution_date': 'DATE', 'symbol': 'VARCHAR', 'side': 'VARCHAR', 'quantity': 'DOUBLE', 'price': 'DOUBLE', 'notional': 'DOUBLE', 'commission': 'DOUBLE', 'slippage': 'DOUBLE', 'reason': 'VARCHAR'},
    'v_sec_form4_buys': {'symbol': 'VARCHAR', 'date': 'DATE', 'shares': 'DOUBLE', 'price': 'DOUBLE'},
    'v_us_company_snapshot': {'rank': 'BIGINT', 'symbol': 'VARCHAR', 'company': 'VARCHAR', 'market_cap_inr': 'DOUBLE', 'price_inr': 'DOUBLE', 'country': 'VARCHAR'},
}
VIEWS = frozenset(SCHEMAS)
SEMANTIC_VIEW_DDL = "\n".join([
    "-- v_sp500_membership is a US market-cap archive, not official S&P 500 membership.",
    "-- Price history is from the local store or current session.",
    "-- Trade ledger and Form 4 purchases may be empty until available in this session.",
    *(
        f"CREATE VIEW {name} AS SELECT "
        + ", ".join(f"CAST(NULL AS {dtype}) AS {column}" for column, dtype in schema.items())
        + " WHERE FALSE;"
        for name, schema in SCHEMAS.items()
    ),
])
SAFE_FUNCS = {'count','sum','avg','min','max','abs','round','floor','ceil','ceiling','coalesce','nullif','lower','upper','length','trim','substring','substr','replace','concat','greatest','least','date_trunc','extract','year','month','day','strftime','cast','try_cast','stddev','stddev_samp','stddev_pop','variance','var_samp','var_pop','median','quantile_cont','row_number','rank','dense_rank','lag','lead','first_value','last_value','case','if','timestamp_trunc','date','time','timestamp'}

class SQLSecurityError(ValueError):
    """SQL violates the read-only query policy."""

class SQLGeneration(StrictModel):
    sql: str = Field(min_length=1)

def _without_leading_comments(sql):
    return re.sub(r'^(?:\s|--[^\n]*(?:\n|$)|/\*[\s\S]*?\*/)*', '', sql)


def _validated_query(sql, max_rows):
    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or not 1 <= max_rows <= 500:
        raise ValueError('max_rows must be an integer from 1 to 500')
    if not isinstance(sql, str) or not re.match(r'^(?:select|with)\b', _without_leading_comments(sql), re.I):
        raise SQLSecurityError('Exactly one SELECT query is required')
    if len(sql) > 20_000:
        raise SQLSecurityError('SQL query exceeds the maximum length')
    try:
        tokens = sqlglot.tokenize(sql, read='duckdb')
        if any(token.token_type == TokenType.SEMICOLON for token in tokens[:-1]):
            raise SQLSecurityError('Exactly one SELECT query is required')
        parsed = sqlglot.parse(sql, read='duckdb')
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError) as e:
        raise duckdb.ParserException(str(e)) from e
    except TypeError as e:
        raise SQLSecurityError(f'Invalid SQL: {e}') from e
    if len(parsed) != 1 or not isinstance(parsed[0], (exp.Select, exp.Union)):
        raise SQLSecurityError('Exactly one SELECT query is required')
    tree = parsed[0]
    # Positive query and relation policy: no SQL commands, table functions or qualified names.
    forbidden = (exp.Command, exp.DDL, exp.DML, exp.Into, exp.Copy, exp.Pragma, exp.Parameter, exp.Placeholder)
    for node in tree.walk():
        if isinstance(node, forbidden):
            raise SQLSecurityError(f'Forbidden SQL construct: {type(node).__name__}')
        if isinstance(node, exp.Table):
            if not isinstance(node.this, exp.Identifier) or node.db or node.catalog:
                raise SQLSecurityError('Only unqualified curated views are allowed')
        if isinstance(node, exp.Func):
            name = node.sql_name().lower()
            if isinstance(node, exp.Anonymous):
                name = node.name.lower()
            if name not in SAFE_FUNCS:
                raise SQLSecurityError(f'Function not allowed: {name}')
    views = {
        source.name.lower()
        for scope in traverse_scope(tree)
        for source in scope.sources.values()
        if isinstance(source, exp.Table)
    }
    if views - VIEWS:
        raise SQLSecurityError('Relation not allowed: ' + ', '.join(sorted(views - VIEWS)))
    limit = tree.args.get('limit')
    if limit is not None:
        value = limit.expression
        if not isinstance(value, exp.Literal) or not value.is_int or int(value.this) < 0:
            raise SQLSecurityError('LIMIT must be a non-negative integer literal')
        cap = min(int(value.this), max_rows)
    else:
        cap = max_rows
    tree.set('limit', exp.Limit(expression=exp.Literal.number(cap)))
    return tree, views


def validate_readonly_sql(sql: str, max_rows: int = 500) -> str:
    """Validate and cap a single SELECT before it can reach DuckDB."""
    tree, _ = _validated_query(sql, max_rows)
    return tree.sql(dialect='duckdb')

def _empty(schema):
    return pd.DataFrame({name: pd.Series(dtype={'VARCHAR': 'string', 'DATE': 'datetime64[ns]', 'DOUBLE': 'float64', 'BIGINT': 'Int64'}[kind]) for name, kind in schema.items()})

def _load_archive(path):
    if not path or not Path(path).is_file():
        return _empty(SCHEMAS['v_sp500_membership'])
    con = duckdb.connect(str(path), read_only=True)
    try:
        if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'market_cap_data' AND table_schema = 'main'").fetchone()[0]:
            return _empty(SCHEMAS['v_sp500_membership'])
        return con.execute('SELECT symbol, date, market_cap FROM market_cap_data').df()
    finally:
        con.close()

def _frames(needed, session_frames, index_db_path, db_path):
    sources = needed - session_frames.keys()
    frames = {name: _empty(SCHEMAS[name]) for name in sources}
    if 'v_sp500_membership' in sources:
        frames['v_sp500_membership'] = _load_archive(index_db_path)
    # The bundled database may be empty; only explicitly named normalized tables
    # are eligible, and the file is always opened read-only.
    from_market_db = sources & {'v_price_history', 'v_trade_ledger', 'v_sec_form4_buys'}
    if from_market_db and db_path and Path(db_path).is_file():
        source = duckdb.connect(str(db_path), read_only=True)
        try:
            tables = {row[0] for row in source.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()}
            if 'v_price_history' in from_market_db and 'market_data' in tables:
                columns = {row[1] for row in source.execute("PRAGMA table_info('market_data')").fetchall()}
                if {'date', 'symbol', 'close_price'} <= columns:
                    frames['v_price_history'] = source.execute('SELECT date, symbol, close_price AS close FROM market_data').df()
            for name in from_market_db & tables:
                frames[name] = source.execute(f'SELECT * FROM {name}').df()
        finally:
            source.close()
    # The fixture root follows the supplied market DB; never fall back to unrelated data.
    snapshot = (
        Path(db_path).parent / 'largest-companies-in-the-usa-by-market-cap.csv'
        if db_path and 'v_us_company_snapshot' in sources else None
    )
    if snapshot and snapshot.is_file():
        frames['v_us_company_snapshot'] = pd.read_csv(snapshot).rename(columns={
            'Rank': 'rank', 'Symbol': 'symbol', 'Name': 'company', 'marketcap': 'market_cap_inr',
            'price (INR)': 'price_inr', 'country': 'country'})
    frames.update({name: session_frames[name] for name in needed & session_frames.keys()})
    if 'v_trade_ledger' in frames:
        aliases = {
            'Signal date': 'signal_date', 'Execution date': 'execution_date', 'Asset': 'symbol',
            'Side': 'side', 'Units': 'quantity', 'Reference price': 'price', 'Notional': 'notional',
            'Commission': 'commission', 'Slippage': 'slippage', 'Reason': 'reason',
        }
        frames['v_trade_ledger'] = frames['v_trade_ledger'].rename(columns=aliases)
    if 'v_sec_form4_buys' in frames:
        frames['v_sec_form4_buys'] = frames['v_sec_form4_buys'].rename(
            columns={'ticker': 'symbol', 'transaction_date': 'date'},
        )
    # Every source, including caller frames, is projected into the public schema.
    for name, frame in frames.items():
        schema = SCHEMAS[name]
        if frame.columns.duplicated().any():
            raise ValueError(f'Duplicate columns in {name}')
        frame = frame.reindex(columns=list(schema)).copy()
        for column, kind in schema.items():
            if kind == 'DATE':
                frame[column] = pd.to_datetime(frame[column], errors='raise')
            elif kind in ('DOUBLE', 'BIGINT'):
                frame[column] = pd.to_numeric(frame[column], errors='raise').astype('float64' if kind == 'DOUBLE' else 'Int64')
            else:
                frame[column] = frame[column].astype('string')
        frames[name] = frame
    return frames

def _json_value(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value if isinstance(value, (str, bool, int)) else str(value)

def _chart(columns, rows, date_columns):
    if not rows:
        return None
    numeric = [c for c in columns if any(isinstance(r[c], (int, float)) and not isinstance(r[c], bool) for r in rows)]
    dates = [c for c in columns if c in date_columns or 'date' in c.lower()]
    category = [c for c in columns if c not in numeric and c not in dates]
    if dates and numeric:
        color = next((c for c in category if c.lower() in ('symbol', 'ticker')), None)
        return ChartSpec(chart_type='line', x=dates[0], y=numeric, color=color, title='Query results')
    if category and numeric and len(rows) <= 30:
        return ChartSpec(chart_type='bar', x=category[0], y=numeric, title='Query results')
    return None


def query_market_sql(question_or_sql: str, *, llm_client=None, session_frames=None, db_path=MARKET_DB, index_db_path=INDEX_DB, max_rows=500) -> SqlQueryResult:
    if not isinstance(question_or_sql, str) or not question_or_sql.strip():
        raise ValueError('A SQL query or question is required')
    # SQL-looking inputs are never sent to the model to bypass policy.
    uncommented = _without_leading_comments(question_or_sql)
    if re.match(r'^(?:select|with|insert|update|delete|drop|alter|create|copy|attach|detach|install|load|export|import|pragma|call)\b', uncommented, re.I):
        initial = question_or_sql
    else:
        if llm_client is None:
            raise ValueError('Natural-language questions require an LLM client')
        initial = llm_client.generate_structured(f'{SEMANTIC_VIEW_DDL}\nQuestion: {question_or_sql}', SQLGeneration, system_prompt='Return one read-only DuckDB SELECT using only these views. Preserve all requested filters and financial semantics.').sql
    session_frames = session_frames or {}
    if any(name not in VIEWS or not isinstance(frame, pd.DataFrame) for name, frame in session_frames.items()):
        raise ValueError('session_frames must map curated view names to DataFrames')
    loaded = set()
    con = duckdb.connect(':memory:', config={'enable_external_access': 'false', 'lock_configuration': 'true', 'threads': '1', 'memory_limit': '512MB'})
    try:
        def execute(candidate):
            tree, touched = _validated_query(candidate, max_rows)
            validated = tree.sql(dialect='duckdb')
            for name, frame in _frames(touched - loaded, session_frames, index_db_path, db_path).items():
                con.register('_input_' + name, frame)
                select = ', '.join(f'CAST({col} AS {kind}) AS {col}' for col, kind in SCHEMAS[name].items())
                con.execute(f'CREATE TEMP VIEW {name} AS SELECT {select} FROM _input_{name}')
                loaded.add(name)
            cap = int(tree.args['limit'].expression.this)
            # Peek one extra row only when the result cap is reached.
            tree.set('limit', exp.Limit(expression=exp.Literal.number(cap + 1 if cap == max_rows else cap)))
            timer = Timer(10.0, con.interrupt)
            timer.daemon = True
            timer.start()
            try:
                cursor = con.execute(tree.sql(dialect='duckdb'))
                cols = [d[0] for d in cursor.description]
                date_columns = {name for name, kind, *_ in cursor.description
                                if str(kind).startswith(('DATE', 'TIMESTAMP'))}
                if len(set(cols)) != len(cols):
                    raise ValueError('Query output column names must be unique')
                data = cursor.fetchall()
            finally:
                timer.cancel()
                timer.join()
            truncated = len(data) > cap
            rows = [{k: _json_value(v) for k, v in zip(cols, row)} for row in data[:cap]]
            return SqlQueryResult(
                sql=validated, rows=rows, columns=cols, row_count=len(rows), truncated=truncated,
                chart_spec=_chart(cols, rows, date_columns),
            )
        def repair(original, error):
            if llm_client is None:
                raise error
            repaired = llm_client.generate_structured(f'{SEMANTIC_VIEW_DDL}\nOriginal request: {question_or_sql}\nSQL: {original}\nDuckDB error: {error}', SQLGeneration, system_prompt='Repair only the SQL error. Preserve all literals, dates, tickers, filters and financial intent. Return one read-only SELECT.').sql
            try:
                before = sqlglot.parse_one(original, read='duckdb')
                after = sqlglot.parse_one(repaired, read='duckdb')
            except sqlglot.errors.ParseError:
                # Malformed input has no reliable AST; both versions remain in the trace.
                return repaired
            literals = lambda tree: Counter((node.this, node.is_string) for node in tree.find_all(exp.Literal))
            if literals(before) != literals(after):
                raise SQLSecurityError('Repair changed query literals; financial intent requires review')
            return repaired
        result, attempts = run_with_bounded_repair(initial, execute, repair, (duckdb.ParserException, duckdb.BinderException, duckdb.ConversionException), max_retries=3 if llm_client else 0)
        result.repair_attempts = attempts
        return result
    finally:
        con.close()
