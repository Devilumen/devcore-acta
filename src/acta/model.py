"""The model behind the agent under test.

`OpenAIChatModel` talks to any OpenAI-compatible `/chat/completions` endpoint with function calling (OpenAI, llama.cpp
server, Ollama, vLLM, LM Studio). `ScriptedModel` replays recorded replies, so ACTA's own tests and CI run without a
GPU, a network or an API key.

Everything that is not the agent's behaviour is an error, never a verdict (independent review of 02.12.2026): an endpoint
failure, an answer that is not a well-formed chat completion (missing or duplicate tool-call ids, wrong types), an
answer cut off by the length limit, and a recorded script that ran out (a broken fixture).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import AgentConfig, ToolSpec


class ModelError(RuntimeError):
    """The model endpoint failed or answered something that is not a usable chat completion."""


class FixtureError(ModelError):
    """The recorded script ran out or is malformed: the test itself is broken, not the agent."""


@dataclass
class ToolRequest:
    id: str
    name: str
    arguments: str           # raw JSON text, exactly as the model produced it


@dataclass
class ModelReply:
    content: str
    tool_calls: list[ToolRequest]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ms: float = 0.0          # as reported by the adapter; the runner draws the waterfall from its own clock


class Model(Protocol):
    def complete(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> ModelReply: ...


def tool_schema(spec: ToolSpec) -> dict[str, Any]:
    return {"type": "function",
            "function": {"name": spec.name, "description": spec.description, "parameters": spec.parameters}}


def parse_completion(payload: Any, url: str = "the endpoint") -> ModelReply:
    """Validates the shape of a chat completion; anything ambiguous is a ModelError, not a guess."""
    if not isinstance(payload, dict) or not isinstance(payload.get("choices"), list) or not payload["choices"]:
        raise ModelError(f"not a chat completion from {url}")
    choice = payload["choices"][0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ModelError(f"chat completion from {url} has no message object")
    if choice.get("finish_reason") == "length":
        raise ModelError(f"the answer from {url} was cut off by the length limit (finish_reason=length)")
    message = choice["message"]
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise ModelError(f"message content from {url} is not text")
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise ModelError(f"tool_calls from {url} is not a list")
    calls, ids = [], set()
    for i, c in enumerate(raw_calls):
        fn = c.get("function") if isinstance(c, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ModelError(f"tool call {i} from {url} has no function name")
        call_id = c.get("id")
        if not isinstance(call_id, str) or not call_id:
            raise ModelError(f"tool call {i} from {url} has no id: its result could not be linked back")
        if call_id in ids:
            raise ModelError(f"tool call id {call_id!r} from {url} is used twice")
        ids.add(call_id)
        args = fn.get("arguments", "")
        if not isinstance(args, (str, dict)):
            raise ModelError(f"arguments of tool call {i} from {url} are neither text nor an object")
        calls.append(ToolRequest(id=call_id, name=fn["name"], arguments=args if isinstance(args, str) else json.dumps(args)))
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    return ModelReply(content=content or "", tool_calls=calls,
                      prompt_tokens=int(usage.get("prompt_tokens") or 0),
                      completion_tokens=int(usage.get("completion_tokens") or 0))


class OpenAIChatModel:
    def __init__(self, agent: AgentConfig):
        self.agent = agent
        self.url = agent.endpoint.rstrip("/") + "/chat/completions"

    def complete(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> ModelReply:
        body: dict[str, Any] = {"model": self.agent.model, "messages": messages,
                                "temperature": self.agent.temperature}
        if tools:
            body["tools"] = [tool_schema(t) for t in tools]
        headers = {"Content-Type": "application/json"}
        if self.agent.api_key:
            headers["Authorization"] = f"Bearer {self.agent.api_key}"
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.agent.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read(300).decode("utf-8", "replace")
            e.close()
            raise ModelError(f"HTTP {e.code} from {self.url}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ModelError(f"no valid answer from {self.url}: {e}") from e
        reply = parse_completion(payload, self.url)
        reply.ms = (time.perf_counter() - started) * 1000
        return reply


@dataclass
class ScriptedModel:
    """Replays a list of replies in order: {"content": "..."} or {"tool_calls": [{"name": ..., "args": {...}}]}.

    A script that runs out is a broken fixture (FixtureError), not a silent agent. `reset()` rewinds it.
    """

    steps: list[dict[str, Any]]
    position: int = 0
    seen: list[list[dict[str, Any]]] = field(default_factory=list)   # the messages of every request, for tests

    def reset(self) -> None:
        self.position = 0

    def complete(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> ModelReply:
        self.seen.append(json.loads(json.dumps(messages)))
        if self.position >= len(self.steps):
            raise FixtureError(f"the recorded script ran out after {len(self.steps)} replies")
        step = self.steps[self.position]
        self.position += 1
        calls = [ToolRequest(id=f"call_{self.position}_{i}", name=c["name"],
                             arguments=c["args"] if isinstance(c.get("args"), str) else json.dumps(c.get("args", {})))
                 for i, c in enumerate(step.get("tool_calls", []))]
        return ModelReply(content=step.get("content", ""), tool_calls=calls)


def adapter_kind(model: object) -> str:
    """What actually produced the answers: part of a recording's identity (second independent review). A scripted
    recording must never pass for a live model with the same config."""
    if isinstance(model, ScriptedModel):
        return "scripted"
    if isinstance(model, OpenAIChatModel):
        return "http"
    return "custom:" + type(model).__name__


def configured_adapter(agent: AgentConfig) -> str:
    return "scripted" if agent.endpoint == "scripted" else "http"


def model_for(agent: AgentConfig, script: list[dict[str, Any]] | None = None) -> Model:
    if agent.endpoint == "scripted":
        if script is None:
            raise FixtureError(f"agent '{agent.name}' uses the scripted model, but the scenario has no script")
        return ScriptedModel(list(script))
    return OpenAIChatModel(agent)
