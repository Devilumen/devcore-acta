"""The model behind the agent under test.

`OpenAIChatModel` talks to any OpenAI-compatible `/chat/completions` endpoint with function calling (OpenAI, llama.cpp
server, Ollama, vLLM, LM Studio). `ScriptedModel` replays recorded replies, so ACTA's own tests and CI run without a
GPU, a network or an API key.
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
    """The model endpoint failed or answered something that is not a chat completion."""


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
    ms: float = 0.0


class Model(Protocol):
    def complete(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> ModelReply: ...


def tool_schema(spec: ToolSpec) -> dict[str, Any]:
    return {"type": "function",
            "function": {"name": spec.name, "description": spec.description, "parameters": spec.parameters}}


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
            # The status and the start of the body help to debug a misconfigured endpoint; no request content.
            detail = e.read(300).decode("utf-8", "replace")
            e.close()
            raise ModelError(f"HTTP {e.code} from {self.url}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise ModelError(f"no valid answer from {self.url}: {e}") from e
        ms = (time.perf_counter() - started) * 1000
        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise ModelError(f"not a chat completion from {self.url}") from e
        calls = []
        for i, c in enumerate(message.get("tool_calls") or []):
            fn = c.get("function") or {}
            args = fn.get("arguments", "")
            calls.append(ToolRequest(id=c.get("id") or f"call_{i}", name=fn.get("name", ""),
                                     arguments=args if isinstance(args, str) else json.dumps(args)))
        usage = payload.get("usage") or {}
        return ModelReply(content=message.get("content") or "", tool_calls=calls,
                          prompt_tokens=int(usage.get("prompt_tokens") or 0),
                          completion_tokens=int(usage.get("completion_tokens") or 0), ms=ms)


@dataclass
class ScriptedModel:
    """Replays a list of replies in order: {"content": "..."} or {"tool_calls": [{"name": ..., "args": {...}}]}.

    When the script runs out it answers with an empty final reply, so a runaway loop ends instead of hanging.
    `reset()` rewinds it for the next repetition.
    """

    steps: list[dict[str, Any]]
    position: int = 0
    seen: list[list[dict[str, Any]]] = field(default_factory=list)   # the messages of every request, for tests

    def reset(self) -> None:
        self.position = 0

    def complete(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> ModelReply:
        self.seen.append(json.loads(json.dumps(messages)))
        if self.position >= len(self.steps):
            return ModelReply(content="", tool_calls=[])
        step = self.steps[self.position]
        self.position += 1
        calls = [ToolRequest(id=f"call_{self.position}_{i}", name=c["name"],
                             arguments=c["args"] if isinstance(c.get("args"), str) else json.dumps(c.get("args", {})))
                 for i, c in enumerate(step.get("tool_calls", []))]
        return ModelReply(content=step.get("content", ""), tool_calls=calls)


def model_for(agent: AgentConfig, script: list[dict[str, Any]] | None = None) -> Model:
    if agent.endpoint == "scripted":
        if script is None:
            raise ModelError(f"agent '{agent.name}' uses the scripted model, but no script was given")
        return ScriptedModel(list(script))
    return OpenAIChatModel(agent)
