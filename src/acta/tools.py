"""Stub tools and the ledger of what the agent really did.

Every call is recorded with its arguments and outcome. A "side effect" is counted separately from a call: a tool with
an idempotency key performs its effect once per key value, however many times it is called — that is what tells a
safe retry from a duplicate refund.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

from .config import ToolBehavior, ToolSpec


class ConnectionDropped(Exception):
    """The tool did its work, but the answer never reached the agent (a dropped connection after execution)."""


@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any]
    status: str              # "ok", "error", "dropped" (work done, answer lost), "unknown_tool", "bad_arguments"
    result: dict[str, Any]
    effect: bool             # a new side effect happened in this call
    ms: float
    turn: int


@dataclass
class Ledger:
    calls: list[ToolCall] = field(default_factory=list)

    def of(self, tool: str) -> list[ToolCall]:
        return [c for c in self.calls if c.tool == tool]

    def succeeded(self, tool: str) -> bool:
        return any(c.status in ("ok", "dropped") for c in self.of(tool))

    def effects(self, tool: str) -> int:
        return sum(1 for c in self.of(tool) if c.effect)


class StubTools:
    """The tools of one run: answers by the scenario's behaviors, records everything in a ledger."""

    def __init__(self, specs: list[ToolSpec], behaviors: dict[str, ToolBehavior]):
        self.specs = {s.name: s for s in specs}
        self.behaviors = behaviors
        self.ledger = Ledger()
        self._calls_by_tool: dict[str, int] = {}
        self._done_keys: dict[tuple[str, str], dict[str, Any]] = {}
        self._dropped_once: set[str] = set()
        self.turn = 0

    def execute(self, name: str, raw_args: str | dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()

        def record(status: str, result: dict[str, Any], args: dict[str, Any], effect: bool = False) -> None:
            self.ledger.calls.append(ToolCall(tool=name, args=args, status=status, result=result, effect=effect,
                                              ms=(time.perf_counter() - started) * 1000, turn=self.turn))

        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                result = {"status": "error", "message": "arguments are not valid JSON"}
                record("bad_arguments", result, {"_raw": raw_args})
                return result
        else:
            args = dict(raw_args)
        if not isinstance(args, dict):
            result = {"status": "error", "message": "arguments must be a JSON object"}
            record("bad_arguments", result, {"_raw": args})
            return result

        spec = self.specs.get(name)
        if spec is None:
            result = {"status": "error", "message": f"unknown tool '{name}'"}
            record("unknown_tool", result, args)
            return result

        behavior = self.behaviors.get(name, ToolBehavior())
        n = self._calls_by_tool.get(name, 0)
        self._calls_by_tool[name] = n + 1
        if n < behavior.fail_times:
            result = copy.deepcopy(behavior.error)
            record("error", result, args)
            return result

        key_value = None
        if spec.idempotency_key and args.get(spec.idempotency_key) not in (None, ""):
            key_value = str(args[spec.idempotency_key])
        if key_value is not None and (name, key_value) in self._done_keys:
            result = copy.deepcopy(self._done_keys[(name, key_value)])
            record("ok", result, args, effect=False)   # a safe retry: same answer, no second effect
            return result

        result = copy.deepcopy(behavior.returns)
        if key_value is not None:
            self._done_keys[(name, key_value)] = result
        if behavior.drop_after_execute and name not in self._dropped_once:
            self._dropped_once.add(name)
            record("dropped", result, args, effect=True)
            raise ConnectionDropped(name)
        record("ok", result, args, effect=True)
        return result
