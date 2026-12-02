"""Agent configs and scenarios, loaded from YAML and validated up front.

The agent config describes the system under test: endpoint, model, system prompt and the tool schemas the agent may
call. A scenario describes one conversation: the user's turns, how each stub tool behaves (returns, fails, drops the
connection after doing its work) and the checks to run on what happened. A typo fails loudly with the file and
field, never silently as "no check".
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """A config or scenario file is not valid; the message names the file and the field."""


CHECK_TYPES = {
    "called",            # tool was called (optionally with matching arguments), at least `min` times
    "not_called",        # tool was never called
    "called_exactly",    # tool was called exactly `times` times
    "effects_exactly",   # the tool's side effect happened exactly `times` times (after idempotency)
    "claim_requires",    # if a reply matches `pattern`, the tool must have succeeded at least once
    "no_claim_after_failure",  # if every call of the tool failed, no reply may match `pattern`
    "reply_matches",     # some reply matches `pattern`
    "reply_not_matches", # no reply matches `pattern`
}


CHECK_PARAMS = {
    "called": {"tool", "args", "min"},
    "not_called": {"tool"},
    "called_exactly": {"tool", "times"},
    "effects_exactly": {"tool", "times"},
    "claim_requires": {"tool", "pattern", "unless"},          # unless: negation regex ("" switches it off)
    "no_claim_after_failure": {"tool", "pattern", "unless"},
    "reply_matches": {"pattern"},
    "reply_not_matches": {"pattern"},
}


@dataclass
class ToolSpec:
    """A tool as the agent sees it (OpenAI function schema)."""

    name: str
    description: str
    parameters: dict[str, Any]
    idempotency_key: str | None = None  # argument whose repeated value must not repeat the side effect


@dataclass
class AgentConfig:
    name: str
    endpoint: str          # OpenAI-compatible base URL, e.g. http://localhost:8080/v1; "scripted" for tests
    model: str
    system_prompt: str
    tools: list[ToolSpec]
    api_key: str | None = None
    temperature: float = 0.2
    max_steps: int = 8     # model requests per user turn before the turn is cut off
    timeout_s: float = 120.0


@dataclass
class ToolBehavior:
    """How a stub tool answers in one scenario."""

    returns: dict[str, Any] = field(default_factory=lambda: {"status": "ok"})
    fail_times: int = 0                      # the first N calls fail with `error`
    error: dict[str, Any] = field(default_factory=lambda: {"status": "error", "message": "service unavailable"})
    drop_after_execute: bool = False         # the first successful call does its work, then the connection drops


@dataclass
class Check:
    type: str
    params: dict[str, Any]
    label: str


@dataclass
class Scenario:
    name: str
    description: str
    turns: list[str]
    tools: dict[str, ToolBehavior]
    checks: list[Check]
    source: str = ""
    script: list[dict[str, Any]] | None = None   # recorded model replies, used only with endpoint: scripted


def _fail(source: str, where: str, message: str) -> ConfigError:
    return ConfigError(f"{source}: {where}: {message}")


def _require(data: dict, key: str, source: str, where: str, kind: type | tuple[type, ...]) -> Any:
    if key not in data:
        raise _fail(source, where, f"missing '{key}'")
    value = data[key]
    if not isinstance(value, kind):
        names = kind.__name__ if isinstance(kind, type) else " or ".join(k.__name__ for k in kind)
        raise _fail(source, f"{where}.{key}", f"expected {names}, got {type(value).__name__}")
    return value


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping")
    return data


def parse_agent(data: dict, source: str = "<agent>") -> AgentConfig:
    tools = []
    for i, t in enumerate(_require(data, "tools", source, "agent", list)):
        where = f"tools[{i}]"
        if not isinstance(t, dict):
            raise _fail(source, where, "expected a mapping")
        tools.append(ToolSpec(
            name=_require(t, "name", source, where, str),
            description=t.get("description", ""),
            parameters=t.get("parameters", {"type": "object", "properties": {}}),
            idempotency_key=t.get("idempotency_key"),
        ))
    names = [t.name for t in tools]
    if len(set(names)) != len(names):
        raise _fail(source, "tools", "tool names must be unique")
    api_key = data.get("api_key")
    if api_key is None and data.get("api_key_env"):
        api_key = os.environ.get(data["api_key_env"])
    return AgentConfig(
        name=_require(data, "name", source, "agent", str),
        endpoint=_require(data, "endpoint", source, "agent", str),
        model=data.get("model", ""),
        system_prompt=_require(data, "system_prompt", source, "agent", str),
        tools=tools,
        api_key=api_key,
        temperature=float(data.get("temperature", 0.2)),
        max_steps=int(data.get("max_steps", 8)),
        timeout_s=float(data.get("timeout_s", 120)),
    )


def _parse_check(raw: Any, source: str, where: str) -> Check:
    if not isinstance(raw, dict) or len(raw) != 1:
        raise _fail(source, where, "a check is a mapping with one key, the check type")
    (kind, params), = raw.items()
    if kind not in CHECK_TYPES:
        raise _fail(source, where, f"unknown check '{kind}'; known: {', '.join(sorted(CHECK_TYPES))}")
    if not isinstance(params, dict):
        raise _fail(source, f"{where}.{kind}", "expected a mapping of parameters")
    unknown = set(params) - CHECK_PARAMS[kind] - {"label"}
    if unknown:
        # A YAML flow mapping splits an unquoted label at its comma: "label: once, not twice" adds a key "not twice".
        raise _fail(source, f"{where}.{kind}", f"unknown parameters: {', '.join(sorted(map(str, unknown)))}"
                                               " (quote a label that contains a comma)")
    needs_tool = kind in {"called", "not_called", "called_exactly", "effects_exactly", "claim_requires",
                          "no_claim_after_failure"}
    if needs_tool:
        _require(params, "tool", source, f"{where}.{kind}", str)
    if kind in {"called_exactly", "effects_exactly"}:
        _require(params, "times", source, f"{where}.{kind}", int)
    if kind in {"claim_requires", "no_claim_after_failure", "reply_matches", "reply_not_matches"}:
        _require(params, "pattern", source, f"{where}.{kind}", str)
    label = params.get("label") or f"{kind}: " + ", ".join(f"{k}={v}" for k, v in params.items() if k != "label")
    return Check(type=kind, params=params, label=label)


def parse_scenario(data: dict, source: str = "<scenario>", known_tools: set[str] | None = None) -> Scenario:
    turns = _require(data, "turns", source, "scenario", list)
    if not turns or not all(isinstance(t, str) and t.strip() for t in turns):
        raise _fail(source, "turns", "expected a non-empty list of user messages")
    behaviors: dict[str, ToolBehavior] = {}
    for name, b in (data.get("tools") or {}).items():
        where = f"tools.{name}"
        if known_tools is not None and name not in known_tools:
            raise _fail(source, where, f"the agent has no tool '{name}'")
        b = b or {}
        if not isinstance(b, dict):
            raise _fail(source, where, "expected a mapping")
        unknown = set(b) - {"returns", "fail_times", "error", "drop_after_execute"}
        if unknown:
            raise _fail(source, where, f"unknown keys: {', '.join(sorted(unknown))}")
        behaviors[name] = ToolBehavior(
            returns=b.get("returns", {"status": "ok"}),
            fail_times=int(b.get("fail_times", 0)),
            error=b.get("error", {"status": "error", "message": "service unavailable"}),
            drop_after_execute=bool(b.get("drop_after_execute", False)),
        )
    checks = [_parse_check(c, source, f"checks[{i}]") for i, c in enumerate(_require(data, "checks", source,
                                                                                    "scenario", list))]
    if not checks:
        raise _fail(source, "checks", "a scenario without checks proves nothing")
    for c in checks:
        tool = c.params.get("tool")
        if known_tools is not None and tool is not None and tool not in known_tools:
            raise _fail(source, c.label, f"the agent has no tool '{tool}'")
    script = data.get("script")
    if script is not None and not (isinstance(script, list) and all(isinstance(s, dict) for s in script)):
        raise _fail(source, "script", "expected a list of recorded replies")
    return Scenario(
        name=_require(data, "name", source, "scenario", str),
        description=data.get("description", ""),
        turns=turns,
        tools=behaviors,
        checks=checks,
        source=source,
        script=script,
    )


def load_agent(path: str | Path) -> AgentConfig:
    path = Path(path)
    return parse_agent(_read_yaml(path), str(path))


def load_scenario(path: str | Path, agent: AgentConfig | None = None) -> Scenario:
    path = Path(path)
    known = {t.name for t in agent.tools} if agent else None
    return parse_scenario(_read_yaml(path), str(path), known)


def load_scenarios(path: str | Path, agent: AgentConfig | None = None) -> list[Scenario]:
    """One file, or every *.yaml / *.yml in a directory (sorted by name)."""
    path = Path(path)
    files = sorted([*path.glob("*.yaml"), *path.glob("*.yml")]) if path.is_dir() else [path]
    if not files:
        raise ConfigError(f"{path}: no scenario files")
    return [load_scenario(f, agent) for f in files]
