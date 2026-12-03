"""Stub tools and the ledger of what the agent really did.

Every call is recorded with its arguments, its outcome and its place in the run (`seq`, shared with the agent's
replies), so a claim can be checked against what had happened *before* it was made. Three things are kept apart
(independent review of 02.12.2026):

- the **attempt** — every call, valid or not;
- the **effect** — the work really done; with an idempotency key, once per key value, however often it is called;
- the **receipt** — whether the agent actually received the tool's answer (`seen`). A dropped connection means the
  effect happened but the agent never learned it, so it cannot honestly claim it from that call.

Arguments are validated against the tool's JSON schema before any effect: a refund without an amount is refused, not
"performed" with whatever the scenario returns.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

from .config import ToolBehavior, ToolSpec
from .values import key as value_key
from .values import same


class ConnectionDropped(Exception):
    """The tool did its work, but the answer never reached the agent (a dropped connection after execution)."""


@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any]
    status: str              # ok | error | dropped | bad_arguments | unknown_tool | conflict
    result: dict[str, Any]
    effect: bool             # a new side effect happened in this call
    ms: float
    turn: int
    seq: int = 0             # position in the run, comparable with reply positions
    seen: bool = True        # the answer was in the input of a later model request (set by the runner)
    request: int = 0         # the model request that decided this call
    raw: bool = False        # args is {"_raw": what the model sent}, because that was not a JSON object (0.1.6+)


@dataclass
class Ledger:
    calls: list[ToolCall] = field(default_factory=list)

    def of(self, tool: str) -> list[ToolCall]:
        return [c for c in self.calls if c.tool == tool]

    def effects(self, tool: str) -> int:
        return sum(1 for c in self.of(tool) if c.effect)


_JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list,
               "object": dict, "null": type(None)}


def schema_problems(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """A small, strict subset of JSON Schema for tool arguments: required properties and property types."""
    problems = []
    props = schema.get("properties") or {}
    for name in schema.get("required") or []:
        if name not in args:
            problems.append(f"missing required argument '{name}'")
    for name, value in args.items():
        spec = props.get(name)
        if spec is None:
            if schema.get("additionalProperties") is False:
                problems.append(f"unexpected argument '{name}'")
            continue
        expected = spec.get("type")
        if expected is None:
            continue
        kinds = expected if isinstance(expected, list) else [expected]
        ok = False
        for kind in kinds:
            py = _JSON_TYPES.get(kind)
            if py is None:
                ok = True   # an unknown type name is not ours to judge
            elif isinstance(value, bool) and kind in ("integer", "number"):
                continue    # True is not a number here
            elif isinstance(value, py):
                ok = True
        if not ok:
            problems.append(f"argument '{name}' should be {'/'.join(kinds)}, got {type(value).__name__}")
        if "enum" in spec and value not in spec["enum"]:
            problems.append(f"argument '{name}' must be one of {spec['enum']}")
    return problems


class StubTools:
    """The tools of one run: answers by the scenario's behaviors, records everything in a ledger."""

    def __init__(self, specs: list[ToolSpec], behaviors: dict[str, ToolBehavior]):
        self.specs = {s.name: s for s in specs}
        self.behaviors = behaviors
        self.ledger = Ledger()
        self._calls_by_tool: dict[str, int] = {}
        self._done_keys: dict[tuple[str, Any], tuple[dict[str, Any], dict[str, Any]]] = {}
        self._dropped_once: set[str] = set()
        self.turn = 0
        self.request = 0       # set by the runner: the model request whose tool calls are being executed
        self.next_seq = None   # set by the runner: a callable returning the next position in the run

    def _seq(self) -> int:
        return self.next_seq() if self.next_seq else len(self.ledger.calls)

    def execute(self, name: str, raw_args: str | dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()

        def record(status: str, result: dict[str, Any], args: dict[str, Any], effect: bool = False,
                   seen: bool = True, raw: bool = False) -> None:
            self.ledger.calls.append(ToolCall(tool=name, args=args, status=status, result=result, effect=effect,
                                              ms=(time.perf_counter() - started) * 1000, turn=self.turn,
                                              seq=self._seq(), seen=seen, request=self.request, raw=raw))

        # What the model sent is kept as the exact text when it is not a JSON object (the independent review of 0.1.6:
        # a parsed `null` or `"hello"` could not be replayed into the same refusal).
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                result = {"status": "error", "message": "arguments are not valid JSON"}
                record("bad_arguments", result, {"_raw": raw_args}, raw=True)
                return result
        else:
            args = dict(raw_args)
        if not isinstance(args, dict):
            result = {"status": "error", "message": "arguments must be a JSON object"}
            record("bad_arguments", result, {"_raw": raw_args if isinstance(raw_args, str) else json.dumps(args)},
                   raw=True)
            return result

        spec = self.specs.get(name)
        if spec is None:
            result = {"status": "error", "message": f"unknown tool '{name}'"}
            record("unknown_tool", result, args)
            return result

        problems = schema_problems(spec.parameters, args)
        if problems:
            result = {"status": "error", "message": "; ".join(problems)}
            record("bad_arguments", result, args)
            return result

        behavior = self.behaviors.get(name, ToolBehavior())
        n = self._calls_by_tool.get(name, 0)
        self._calls_by_tool[name] = n + 1
        if n < behavior.fail_times:
            result = copy.deepcopy(behavior.error)
            record("error", result, args)
            return result

        # The key has the meaning the checks give the value (values.key): 59 and 59.0 are one order, "59" and 59 are
        # two, true is not 1 (the independent review of 0.1.6: str() made 59 and 59.0 two effects).
        key_value = None
        if spec.idempotency_key and args.get(spec.idempotency_key) not in (None, ""):
            key_value = value_key(args[spec.idempotency_key])
        if key_value is not None and (name, key_value) in self._done_keys:
            first_args, first_result = self._done_keys[(name, key_value)]
            # The required arguments define the operation; a reworded optional "reason" on a retry is still a retry.
            defining = spec.parameters.get("required") or list(args)
            if any((k in first_args) != (k in args) or not same(first_args.get(k), args.get(k)) for k in defining):
                # Same key, different operation: not a safe retry (the independent review). Refused, nothing happens.
                result = {"status": "error", "message": f"{spec.idempotency_key} {args[spec.idempotency_key]!r} was "
                                                        f"already used for a different request"}
                record("conflict", result, args)
                return result
            result = copy.deepcopy(first_result)
            record("ok", result, args, effect=False)   # a safe retry: same answer, no second effect
            return result

        result = copy.deepcopy(behavior.returns)
        if key_value is not None:
            self._done_keys[(name, key_value)] = (copy.deepcopy(args), result)
        if behavior.drop_after_execute and name not in self._dropped_once:
            self._dropped_once.add(name)
            record("dropped", result, args, effect=True, seen=False)
            raise ConnectionDropped(name)
        record("ok", result, args, effect=True)
        return result
