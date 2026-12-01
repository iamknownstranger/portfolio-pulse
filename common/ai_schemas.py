"""Shared validated contracts for the AI research workspace."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class RepairAttempt(StrictModel):
    attempt: int
    error_type: str
    error_message: str
    original_input: str
    repaired_input: str
    succeeded: bool
    latency_ms: float


class ToolCallTrace(StrictModel):
    tool_name: str
    arguments: dict
    output_summary: dict = Field(default_factory=dict)
    latency_ms: float = 0.0
    cache_hit: bool = False
    repair_attempts: list[RepairAttempt] = Field(default_factory=list)
    error: str | None = None


class ChartSpec(StrictModel):
    chart_type: Literal["line", "bar", "scatter", "area", "table"]
    x: str | None = None
    y: list[str] = Field(default_factory=list)
    color: str | None = None
    title: str = ""


class SqlQueryResult(StrictModel):
    sql: str
    rows: list[dict] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    chart_spec: ChartSpec | None = None
    repair_attempts: list[RepairAttempt] = Field(default_factory=list)


class Citation(StrictModel):
    source_type: Literal["sec_filing", "quant_tool", "sql_query"]
    label: str
    url: str | None = None
    excerpt: str
    filing_date: str | None = None


class StressScenarioSpec(StrictModel):
    name: str
    description: str
    asset_shocks: dict[str, Annotated[float, Field(ge=-1, le=10)]] = Field(default_factory=dict)
    default_shock: float = Field(default=0.0, ge=-1, le=10)
    correlation_shift: float = Field(default=0.0, ge=0, le=1)
    volatility_multiplier: float = Field(default=1.0, ge=0, le=10)


class ProposedMutation(StrictModel):
    mutation_type: Literal["weights", "backtest_config", "stress_scenario"]
    summary: str
    payload: dict


class AgentResponse(StrictModel):
    answer_markdown: str
    tool_traces: list[ToolCallTrace] = Field(default_factory=list)
    sql_results: list[SqlQueryResult] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    proposed_mutations: list[ProposedMutation] = Field(default_factory=list)
    numeric_grounding: list[dict] = Field(default_factory=list)
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cost_is_estimated: bool = False
    total_latency_ms: float = 0.0
    mode: Literal["demo", "live"]
