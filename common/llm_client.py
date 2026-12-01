"""Provider-neutral structured output and tool calling, with offline replay."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

DEFAULT_OPENAI_MODEL = "gpt-5.4-mini"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

T = TypeVar("T", bound=BaseModel)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolTurn:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    def generate_structured(self, prompt: str, schema: type[T], system_prompt: str | None = None) -> T: ...
    def generate_with_tools(self, messages: list[dict], tools: list[dict], system_prompt: str | None = None) -> ToolTurn: ...


def _normalize_call(call):
    function = call.get("function", call)
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return ToolCall(id=call.get("id", ""), name=function["name"], arguments=arguments)


class OpenAICompatibleClient:
    def __init__(self, api_key: str, model: str = DEFAULT_OPENAI_MODEL,
                 base_url: str = "https://api.openai.com/v1", timeout: float = 30.0):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("An API key is required for the selected live provider")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self._api_key = api_key.strip()
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.prompt_tokens = self.completion_tokens = 0

    def _request(self, messages, **options):
        try:
            from openai import APITimeoutError, DefaultHttpxClient, OpenAI
        except ImportError:
            raise RuntimeError("Install the openai package to use a live LLM provider") from None
        try:
            with OpenAI(
                api_key=self._api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,
                http_client=DefaultHttpxClient(follow_redirects=False, trust_env=False),
            ) as client:
                result = client.chat.completions.create(
                    model=self.model, messages=messages, **options,
                ).model_dump()
        except APITimeoutError:
            raise TimeoutError("LLM provider request timed out") from None
        except Exception as exc:
            # Provider exceptions may contain credentials or sensitive request content.
            status = getattr(exc, "status_code", None)
            if status is not None:
                raise RuntimeError(f"LLM provider returned HTTP {status}") from None
            raise RuntimeError("LLM provider request failed") from None
        usage = result.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        return result

    @staticmethod
    def _messages(messages, system_prompt):
        return ([{"role": "system", "content": system_prompt}] if system_prompt else []) + list(messages)

    def generate_structured(self, prompt, schema, system_prompt=None):
        messages = self._messages([{"role": "user", "content": prompt}], system_prompt)
        result = self._request(messages, response_format={
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        })
        content = self._message(result).get("content")
        return schema.model_validate_json(content, strict=True)

    def generate_with_tools(self, messages, tools, system_prompt=None):
        result = self._request(self._messages(messages, system_prompt), **({"tools": tools} if tools else {}))
        message = self._message(result)
        usage = result.get("usage") or {}
        return ToolTurn(
            text=message.get("content") or "",
            calls=[_normalize_call(call) for call in message.get("tool_calls") or []],
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )

    @staticmethod
    def _message(result):
        choices = result.get("choices")
        if not choices or not choices[0].get("message") or choices[0]["message"].get("refusal"):
            raise RuntimeError("LLM provider returned no usable completion")
        return choices[0]["message"]


class GeminiClient(OpenAICompatibleClient):
    """Gemini through Google's OpenAI-compatible REST endpoint; no SDK required."""
    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL, timeout: float = 30.0,
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"):
        super().__init__(api_key=api_key, model=model, base_url=base_url, timeout=timeout)


class DeterministicMockClient:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.prompt_tokens = self.completion_tokens = 0

    def _next(self):
        if not self.responses:
            raise RuntimeError("Mock client has no scripted responses remaining")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def generate_structured(self, prompt, schema, system_prompt=None):
        response = self._next()
        if isinstance(response, schema):
            return response
        if isinstance(response, str):
            return schema.model_validate_json(response, strict=True)
        return schema.model_validate(response, strict=True)

    def generate_with_tools(self, messages, tools, system_prompt=None):
        response = self._next()
        if isinstance(response, ToolTurn):
            turn = response
        elif isinstance(response, str):
            turn = ToolTurn(text=response)
        else:
            turn = ToolTurn(
                text=response.get("text", ""),
                calls=[call if isinstance(call, ToolCall) else _normalize_call(call)
                       for call in response.get("calls", [])],
                prompt_tokens=response.get("prompt_tokens", 0),
                completion_tokens=response.get("completion_tokens", 0),
            )
        self.prompt_tokens += turn.prompt_tokens
        self.completion_tokens += turn.completion_tokens
        return turn
