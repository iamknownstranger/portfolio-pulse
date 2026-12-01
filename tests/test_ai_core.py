from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import openai
import pytest
from pydantic import ValidationError

from common.ai_cache import AICache, cache_key
from common.ai_schemas import AgentResponse, ChartSpec, StressScenarioSpec
from common.llm_client import DeterministicMockClient, GeminiClient, OpenAICompatibleClient, ToolTurn
from common.repair import RepairExhaustedError, run_with_bounded_repair


def test_models_are_strict_and_have_isolated_defaults():
    with pytest.raises(ValidationError):
        ChartSpec(chart_type="pie")
    with pytest.raises(ValidationError):
        ChartSpec(chart_type="line", unknown=True)
    with pytest.raises(ValidationError):
        StressScenarioSpec(name="Example", description="", default_shock=float("nan"))
    a = AgentResponse(answer_markdown="", mode="demo")
    b = AgentResponse(answer_markdown="", mode="demo")
    a.numeric_grounding.append({"x": 1})
    assert b.numeric_grounding == []


def test_cache_lru_ttl_and_hash(tmp_path, monkeypatch):
    import common.ai_cache as module

    now = [100.0]
    monkeypatch.setattr(module.time, "time", lambda: now[0])
    cache = AICache(tmp_path / "cache.db", max_entries=2, ttl_seconds=10)
    assert cache_key("a", {"b": 1, "a": 2}) == cache_key("a", {"a": 2, "b": 1})
    cache.set("a", [1, 2])
    now[0] += 1
    cache.set("b", {"x": 2})
    now[0] += 1
    assert cache.get("a") == [1, 2]
    now[0] += 1
    cache.set("c", 3)
    assert cache.get("b") is None
    now[0] += 11
    assert cache.get("a") is None
    assert (cache.hits, cache.misses) == (1, 2)
    cache.close()


def test_cache_fallback_and_serialized_concurrent_access(tmp_path):
    file = tmp_path / "file"
    file.write_text("regular file")
    cache = AICache(file / "cache.db")

    def round_trip(value):
        cache.set(str(value), value)
        return cache.get(str(value))

    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            assert list(executor.map(round_trip, range(12))) == list(range(12))
        assert cache.hits == 12
    finally:
        cache.close()


def test_repair_success_and_exhaustion():
    def execute(value):
        if value < 2:
            raise ValueError("bad")
        return value

    result, attempts = run_with_bounded_repair(0, execute, lambda p, e: p + 1, (ValueError,))
    assert result == 2
    assert [a.succeeded for a in attempts] == [False, True]
    assert [a.attempt for a in attempts] == [1, 2]
    with pytest.raises(RepairExhaustedError) as exc:
        run_with_bounded_repair(0, execute, lambda p, e: 0, (ValueError,))
    assert len(exc.value.repair_attempts) == 3
    with pytest.raises(ValueError):
        run_with_bounded_repair(0, execute, lambda p, e: 1, (ValueError,), max_retries=4)


def test_repair_does_not_retry_nonretryable():
    calls = []

    def execute(value):
        calls.append(value)
        if value == 0:
            raise ValueError("bad")
        raise TimeoutError("offline")

    with pytest.raises(TimeoutError) as exc:
        run_with_bounded_repair(0, execute, lambda p, e: 1, (ValueError, TimeoutError))
    assert calls == [0, 1]
    assert len(exc.value.repair_attempts) == 1


def test_mock_structured_and_tool_turn():
    client = DeterministicMockClient([
        {"chart_type": "line"},
        {"text": "ok", "calls": [{"id": "1", "function": {"name": "lookup", "arguments": '{"x": 1}'}}],
         "prompt_tokens": 4, "completion_tokens": 2},
    ])
    assert client.generate_structured("", ChartSpec).chart_type == "line"
    turn = client.generate_with_tools([], [])
    assert isinstance(turn, ToolTurn) and turn.calls[0].arguments == {"x": 1}
    assert client.prompt_tokens + client.completion_tokens == 6
    with pytest.raises(ValueError):
        GeminiClient("")


def test_live_client_uses_sdk_without_retries_and_sanitizes_errors(monkeypatch):
    seen = {}

    class Client:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.chat = SimpleNamespace(completions=self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.http_close()

        def http_close(self):
            seen["http_client"].close()

        def create(self, **kwargs):
            return SimpleNamespace(model_dump=lambda: {
                "choices": [{"message": {"content": "hello", "tool_calls": []}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            })

    monkeypatch.setattr(openai, "OpenAI", Client)
    client = OpenAICompatibleClient("secret", timeout=4)
    assert client.generate_with_tools([], []).text == "hello"
    assert seen["max_retries"] == 0 and seen["timeout"] == 4
    assert not seen["http_client"].follow_redirects
    assert not seen["http_client"].trust_env
    assert client.prompt_tokens == 3

    def fail(self, **kwargs):
        raise RuntimeError("secret provider data")

    monkeypatch.setattr(Client, "create", fail)
    with pytest.raises(RuntimeError, match="LLM provider request failed") as exc:
        client.generate_with_tools([], [])
    assert "secret" not in str(exc.value)
