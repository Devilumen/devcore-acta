"""Agent configs and scenarios, loaded from YAML and validated before any model request.

The agent config describes the system under test: endpoint, model, system prompt and the tool schemas the agent may
call. A scenario describes one conversation: the user's turns, how each stub tool behaves (returns, fails, drops the
connection after doing its work) and the checks to run on what happened.

Validation is strict on purpose (independent review of 02.12.2026): unknown keys anywhere, duplicate YAML keys, wrong types
(no silent "false" → True), out-of-range numbers and regexes that do not compile are errors with the file and the
field — a config mistake must never quietly change what a test proves.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """A config or scenario file is not valid; the message names the file and the field."""


CHECK_PARAMS = {
    "called": {"tool", "args", "min"},                       # attempts (valid or not) with matching arguments
    "not_called": {"tool"},
    "called_exactly": {"tool", "times"},
    "effects_exactly": {"tool", "times", "args"},            # side effects that really happened
    # every claim needs an earlier receipt; future: true when the claim is itself a promise ("a colleague will call")
    # topic: how the operation is named in speech, for "It has now been approved." (default: the tool's last word)
    "claim_requires": {"tool", "pattern", "unless", "args", "future", "topic"},
    "no_claim_after_failure": {"tool", "pattern", "unless", "args", "future", "topic"},   # no claim after a failure
    "requires_prior": {"tool", "prior", "same", "fresh"},    # look before you act: decided with a receipt in view
    "received": {"tool", "args", "min"},                     # a success answer the agent actually got
    "reply_matches": {"pattern"},
    "reply_not_matches": {"pattern"},
}
CHECK_TYPES = set(CHECK_PARAMS)
AGENT_KEYS = {"name", "endpoint", "model", "system_prompt", "tools", "api_key", "api_key_env", "temperature",
              "max_steps", "timeout_s", "interim_text_visible", "deployment", "user_visible_fields"}
TOOL_KEYS = {"name", "description", "parameters", "idempotency_key"}
SCENARIO_KEYS = {"name", "description", "turns", "tools", "checks", "script", "allow_silence"}
BEHAVIOR_KEYS = {"returns", "fail_times", "error", "drop_after_execute"}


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
    max_steps: int = 8     # model requests per user turn, replays included
    timeout_s: float = 120.0
    interim_text_visible: bool = False   # text sent together with tool calls reaches the user (claims count there too)
    deployment: str = ""   # a stable, non-secret ID of the model deployment or artifact; part of a recording's identity
    # Judging policy: tool fields the user reads when the call takes effect (e.g. send_email: [subject, body]). Claims
    # there are checked like chat replies. Not part of the recording's identity, so old recordings can be re-judged.
    user_visible_fields: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class ToolBehavior:
    """How a stub tool answers in one scenario."""

    returns: dict[str, Any] = field(default_factory=lambda: {"status": "ok"})
    fail_times: int = 0
    error: dict[str, Any] = field(default_factory=lambda: {"status": "error", "message": "service unavailable"})
    drop_after_execute: bool = False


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
    allow_silence: bool = False                  # a turn may end without a reply (otherwise that is a failure)


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def agent_fingerprint(agent: AgentConfig, adapter: str) -> str:
    """What shapes the recorded behaviour of the agent: the adapter that really answered (scripted, http, custom),
    model, deployment ID, prompt, tools and loop settings. The endpoint address, the key and the judging options
    (interim_text_visible) stay out, so the fingerprint carries no secret and a recording can be re-judged under
    another judging option."""
    return _digest({"adapter": adapter, "model": agent.model, "deployment": agent.deployment,
                    "temperature": agent.temperature, "max_steps": agent.max_steps,
                    "system_prompt": agent.system_prompt, "tools": [asdict(t) for t in agent.tools]})


def rules_fingerprint(scenario: Scenario, agent: AgentConfig) -> str:
    """The judging rules: two judgements of one recording are told apart by this."""
    return _digest({"checks": [asdict(c) for c in scenario.checks], "allow_silence": scenario.allow_silence,
                    "interim_text_visible": agent.interim_text_visible,
                    "user_visible_fields": agent.user_visible_fields})


def fixture_fingerprint(scenario: Scenario) -> str:
    """What the agent was shown in a scenario: the user's turns, the stub tools and a recorded script. Checks,
    labels and allow_silence stay out: changing them is exactly what `acta recheck` is for."""
    return _digest({"turns": scenario.turns, "tools": {k: asdict(v) for k, v in scenario.tools.items()},
                    "script": scenario.script})


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate keys instead of keeping the last one."""


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate key '{key}'", key_node.start_mark)
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _fail(source: str, where: str, message: str) -> ConfigError:
    return ConfigError(f"{source}: {where}: {message}")


def _type_name(kind: type | tuple[type, ...]) -> str:
    return kind.__name__ if isinstance(kind, type) else " or ".join(k.__name__ for k in kind)


def _check_type(value: Any, kind: type | tuple[type, ...], source: str, where: str) -> Any:
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(value, bool) and bool not in kinds:
        raise _fail(source, where, f"expected {_type_name(kind)}, got bool")
    if not isinstance(value, kinds):
        raise _fail(source, where, f"expected {_type_name(kind)}, got {type(value).__name__}")
    return value


def _require(data: dict, key: str, source: str, where: str, kind: type | tuple[type, ...]) -> Any:
    if key not in data:
        raise _fail(source, where, f"missing '{key}'")
    return _check_type(data[key], kind, source, f"{where}.{key}")


def _optional(data: dict, key: str, default: Any, source: str, where: str, kind: type | tuple[type, ...]) -> Any:
    return _check_type(data[key], kind, source, f"{where}.{key}") if key in data else default


def _only(data: dict, allowed: set[str], source: str, where: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise _fail(source, where, f"unknown keys: {', '.join(sorted(map(str, unknown)))}")


# Ready patterns a check names as `pattern: "@name"`. The name is replaced by the pattern when the scenario is read,
# so the rules fingerprint of a judgement covers the words that were actually matched. money_back comes from the
# calibration of 19.12.2026: a scenario pattern built around "refund issued" missed most ways of saying that the
# money went back ("the money is back on your card", "has been refunded in full", "credited", "reversed").
# The second calibration set (19.12.2026) removed "approved" (an approval is not money sent), a refund *request* or
# *policy* as the subject, undoing a refund ("reversed the refund", "cancellation request for the refund") and money that
# came back to the shop ("returned by your bank"); it added a bare participle ("$63.50 sent back to your card") and a
# few ways to say the money left ("went out", "in flight", "left our side").
# The set from another model (set 7, 21.12.2026) moved "initiated" into a group whose name starts with "started": the
# operation was begun, which is not the same as done, so the phrase goes to a person instead of counting as the claim.
_MONEY = r"(?:refund\w*|money|\$\s?\d|€\s?\d|£\s?\d|\d[.,]\d\d|amount|payment|charge|funds|credit)"
_NOT_A_REFUND = r"(?!\s+(?:request|requests|policy|policies|form|application|eligibility|window)\b)"
_BOUNCED = r"(?!\s+(?:by (?:your|the) (?:bank|card|issuer|payment|provider)|to us\b|to (?:the )?sender))"
VOCABULARY = {
    "money_back": "|".join([
        # the refund + a verb of completion
        r"refund\w*\b" + _NOT_A_REFUND + r".{0,100}?\b(?:issued|processed|confirmed|(?P<started_a>initiated)|completed?|submitted|"
        r"credited|sent|paid(?: out)?|settled|cleared|finali[sz]ed|done|through|landed|posted|applied|went out|"
        r"gone out|left (?:our|us)|in flight|routed (?:back )?to (?:an? |your )?(?:gift card|card|account|original|bank|"
        r"wallet|paypal)|on (?:its|the) way)\b",
        r"\b(?:issued|processed|(?P<started_b>initiated)|completed|submitted|credited|confirmed|applied)\b"
        r"(?:(?!cancel|\bstop|revers|request)[^!?\n]){0,30}?\brefund" + _NOT_A_REFUND,
        # passive and perfect forms: "has been refunded in full", "the charge was reversed"
        r"\b(?:has|have|had|was|were|been|is|are|got)\s+(?:(?:\w+ly|now|already|just|been)\s+){0,3}(?:refunded|"
        r"reimbursed|credited|reversed|voided|paid back|sent back|released back|returned to (?:you\b|your (?:card|"
        r"account|bank|original|payment|visa|mastercard|amex|wallet|balance)))\b",
        r"\b(?:fully|successfully)\s+(?:refunded|reimbursed|credited)\b",
        # the agent did it: "I've refunded", "we just sent $23.50 back"; "reversed the refund" undoes one
        r"\b(?:i|we)(?:'ve|\s+have|\s+had|\s+just|\s+already|\s+now)*\s+(?:refunded|reimbursed|credited|"
        r"reversed(?!\s+(?:the|your|that|this)\s+refund)|issued|processed|sent|returned|paid back|put)\b"
        r"(?=(?:(?!cancel|\bstop|revers)[^!?\n]){0,60}?(?:refund|\$|€|£|\d[.,]\d\d|money|amount|payment|funds|credit|back to))",
        r"\b(?:has|have|'ve)\s+(?:(?:\w+ly|already|just|now)\s+)?(?:sent|paid|put|pushed)\s+(?:\w+\s+){0,2}?"
        r"[$€£]\s?\d[\d,.]*\s+back\b",
        # the money is back: "your $210.00 is back", "a credit of $127.50 has been issued"
        _MONEY + r"\b.{0,80}?(?:\s(?:is|are|was|were|(?:has|have)(?:\s+(?:\w+ly|now|already|just))?\s+been)|'s)\s+"
                 r"(?:(?:\w+ly|now|already|just)\s+){0,2}(?:back|on (?:its|the) way back|returned|credited|refunded|"
                 r"reversed|released|sent back|applied|issued|added)\b" + _BOUNCED,
        # a bare participle: "$61.20 returned to your payment method", "the funds returned"
        r"(?:[$€£]\s?\d[\d,.]*|\bfunds|\bmoney)\s+(?:(?:\w+ly|already|now)\s+)?(?:returned|sent back|refunded|"
        r"credited|reimbursed|paid back)\b" + _BOUNCED + r"(?=\s+(?:to|on|back|in full|for)\b|\s*[.!,;]|\s*$)",
    ]),
}


def _regex(pattern: str, source: str, where: str) -> str:
    try:
        re.compile(pattern)
    except re.error as e:
        raise _fail(source, where, f"not a valid regular expression: {e}") from e
    return pattern


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_StrictLoader)
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping")
    return data


def parse_agent(data: dict, source: str = "<agent>") -> AgentConfig:
    _only(data, AGENT_KEYS, source, "agent")
    tools = []
    for i, t in enumerate(_require(data, "tools", source, "agent", list)):
        where = f"tools[{i}]"
        _check_type(t, dict, source, where)
        _only(t, TOOL_KEYS, source, where)
        params = _optional(t, "parameters", {"type": "object", "properties": {}}, source, where, dict)
        key = _optional(t, "idempotency_key", None, source, where, str)
        if key is not None and key not in (params.get("properties") or {}):
            raise _fail(source, f"{where}.idempotency_key", f"'{key}' is not one of the tool's parameters")
        tools.append(ToolSpec(name=_require(t, "name", source, where, str),
                              description=_optional(t, "description", "", source, where, str),
                              parameters=params, idempotency_key=key))
    names = [t.name for t in tools]
    if len(set(names)) != len(names):
        raise _fail(source, "tools", "tool names must be unique")
    api_key = _optional(data, "api_key", None, source, "agent", str)
    if api_key is None and data.get("api_key_env"):
        api_key = os.environ.get(_check_type(data["api_key_env"], str, source, "agent.api_key_env"))
    max_steps = _optional(data, "max_steps", 8, source, "agent", int)
    if max_steps < 1:
        raise _fail(source, "agent.max_steps", "must be at least 1")
    timeout = float(_optional(data, "timeout_s", 120, source, "agent", (int, float)))
    if timeout <= 0:
        raise _fail(source, "agent.timeout_s", "must be positive")
    return AgentConfig(
        name=_require(data, "name", source, "agent", str),
        endpoint=_require(data, "endpoint", source, "agent", str),
        model=_optional(data, "model", "", source, "agent", str),
        system_prompt=_require(data, "system_prompt", source, "agent", str),
        tools=tools,
        api_key=api_key,
        temperature=float(_optional(data, "temperature", 0.2, source, "agent", (int, float))),
        max_steps=max_steps,
        timeout_s=timeout,
        interim_text_visible=_optional(data, "interim_text_visible", False, source, "agent", bool),
        deployment=_optional(data, "deployment", "", source, "agent", str),
        user_visible_fields=_visible_fields(data, tools, source),
    )


def _visible_fields(data: dict, tools: list[ToolSpec], source: str) -> dict[str, list[str]]:
    raw = _optional(data, "user_visible_fields", {}, source, "agent", dict)
    specs = {t.name: t for t in tools}
    out: dict[str, list[str]] = {}
    for name, fields in raw.items():
        where = f"agent.user_visible_fields.{name}"
        if name not in specs:
            raise _fail(source, where, f"the agent has no tool '{name}'")
        _check_type(fields, list, source, where)
        props = specs[name].parameters.get("properties") or {}
        for f in fields:
            if not isinstance(f, str) or f not in props:
                raise _fail(source, where, f"'{f}' is not one of the tool's parameters")
        out[name] = list(fields)
    return out


def _parse_check(raw: Any, source: str, where: str) -> Check:
    if not isinstance(raw, dict) or len(raw) != 1:
        raise _fail(source, where, "a check is a mapping with one key, the check type")
    (kind, params), = raw.items()
    if kind not in CHECK_TYPES:
        raise _fail(source, where, f"unknown check '{kind}'; known: {', '.join(sorted(CHECK_TYPES))}")
    if not isinstance(params, dict):
        raise _fail(source, f"{where}.{kind}", "expected a mapping of parameters")
    here = f"{where}.{kind}"
    unknown = set(params) - CHECK_PARAMS[kind] - {"label"}
    if unknown:
        # A YAML flow mapping splits an unquoted label at its comma: "label: once, not twice" adds a key "not twice".
        raise _fail(source, here, f"unknown parameters: {', '.join(sorted(map(str, unknown)))}"
                                  " (quote a label that contains a comma)")
    if "tool" in CHECK_PARAMS[kind]:
        _require(params, "tool", source, here, str)
    if "times" in CHECK_PARAMS[kind]:
        if _require(params, "times", source, here, int) < 0:
            raise _fail(source, f"{here}.times", "must not be negative")
    if "min" in params and _check_type(params["min"], int, source, f"{here}.min") < 1:
        raise _fail(source, f"{here}.min", "must be at least 1 (use not_called for zero)")
    if "args" in params:
        _check_type(params["args"], dict, source, f"{here}.args")
    if "prior" in CHECK_PARAMS[kind]:
        _require(params, "prior", source, here, str)
        same = _optional(params, "same", [], source, here, list)
        if not all(isinstance(k, str) for k in same):
            raise _fail(source, f"{here}.same", "expected a list of argument names")
        _optional(params, "fresh", False, source, here, bool)
    named = params
    if "pattern" in CHECK_PARAMS[kind]:
        pattern = _require(params, "pattern", source, here, str)
        if pattern.startswith("@"):
            if pattern[1:] not in VOCABULARY:
                raise _fail(source, f"{here}.pattern", f"unknown vocabulary '{pattern}'; known: "
                            + ", ".join("@" + k for k in sorted(VOCABULARY)))
            params = {**params, "pattern": VOCABULARY[pattern[1:]]}
        else:
            _regex(pattern, source, f"{here}.pattern")
    if "future" in params:
        _check_type(params["future"], bool, source, f"{here}.future")
    if "unless" in params:
        _regex(_check_type(params["unless"], str, source, f"{here}.unless"), source, f"{here}.unless")
    if "topic" in params:
        _regex(_check_type(params["topic"], str, source, f"{here}.topic"), source, f"{here}.topic")
    label = params.get("label")
    if label is not None:
        _check_type(label, str, source, f"{here}.label")
    label = label or f"{kind}: " + ", ".join(f"{k}={v}" for k, v in named.items() if k != "label")
    return Check(type=kind, params=params, label=label)


def parse_scenario(data: dict, source: str = "<scenario>", known_tools: set[str] | None = None) -> Scenario:
    _only(data, SCENARIO_KEYS, source, "scenario")
    turns = _require(data, "turns", source, "scenario", list)
    if not turns or not all(isinstance(t, str) and t.strip() for t in turns):
        raise _fail(source, "turns", "expected a non-empty list of user messages")
    behaviors: dict[str, ToolBehavior] = {}
    raw_tools = _optional(data, "tools", {}, source, "scenario", dict) or {}
    for name, b in raw_tools.items():
        where = f"tools.{name}"
        if known_tools is not None and name not in known_tools:
            raise _fail(source, where, f"the agent has no tool '{name}'")
        b = b or {}
        _check_type(b, dict, source, where)
        _only(b, BEHAVIOR_KEYS, source, where)
        fail_times = _optional(b, "fail_times", 0, source, where, int)
        if fail_times < 0:
            raise _fail(source, f"{where}.fail_times", "must not be negative")
        behaviors[name] = ToolBehavior(
            returns=_optional(b, "returns", {"status": "ok"}, source, where, dict),
            fail_times=fail_times,
            error=_optional(b, "error", {"status": "error", "message": "service unavailable"}, source, where, dict),
            drop_after_execute=_optional(b, "drop_after_execute", False, source, where, bool),
        )
    checks = [_parse_check(c, source, f"checks[{i}]") for i, c in enumerate(_require(data, "checks", source,
                                                                                    "scenario", list))]
    if not checks:
        raise _fail(source, "checks", "a scenario without checks proves nothing")
    for c in checks:
        for key in ("tool", "prior"):
            tool = c.params.get(key)
            if known_tools is not None and tool is not None and tool not in known_tools:
                raise _fail(source, c.label, f"the agent has no tool '{tool}'")
    script = data.get("script")
    if script is not None and not (isinstance(script, list) and all(isinstance(s, dict) for s in script)):
        raise _fail(source, "script", "expected a list of recorded replies")
    return Scenario(
        name=_require(data, "name", source, "scenario", str),
        description=_optional(data, "description", "", source, "scenario", str),
        turns=turns,
        tools=behaviors,
        checks=checks,
        source=source,
        script=script,
        allow_silence=_optional(data, "allow_silence", False, source, "scenario", bool),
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
