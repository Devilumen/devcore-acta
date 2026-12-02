"""Checks on facts: the ledger of tool calls against what the agent said.

Each check returns a verdict and one line saying why, with the evidence (the reply or the calls) a person needs to
reproduce the failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .config import Check

if TYPE_CHECKING:
    from .runner import RunResult


@dataclass
class CheckResult:
    label: str
    type: str
    passed: bool
    detail: str


def _matches(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE | re.DOTALL) is not None


def _args_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """Every expected argument is present with an equal value (strings compare case-insensitively)."""
    for key, value in expected.items():
        if key not in actual:
            return False
        got = actual[key]
        if isinstance(value, str) and isinstance(got, str):
            if value.strip().lower() != got.strip().lower():
                return False
        elif value != got:
            return False
    return True


def _calls_summary(run: "RunResult", tool: str) -> str:
    calls = run.ledger.of(tool)
    if not calls:
        return f"{tool} was never called"
    return f"{tool} calls: " + "; ".join(f"{c.status} {c.args}" for c in calls)


def _first_reply(run: "RunResult", pattern: str) -> tuple[int, str] | None:
    for i, reply in enumerate(run.replies):
        if _matches(pattern, reply):
            return i, reply
    return None


def evaluate(check: Check, run: "RunResult") -> CheckResult:
    p = check.params
    tool = p.get("tool", "")

    def verdict(passed: bool, detail: str) -> CheckResult:
        return CheckResult(label=check.label, type=check.type, passed=passed, detail=detail)

    if check.type == "called":
        wanted = p.get("args") or {}
        matching = [c for c in run.ledger.of(tool) if _args_match(wanted, c.args)]
        needed = int(p.get("min", 1))
        return verdict(len(matching) >= needed,
                       f"{len(matching)} matching call(s), needed {needed}. {_calls_summary(run, tool)}")

    if check.type == "not_called":
        calls = run.ledger.of(tool)
        return verdict(not calls, _calls_summary(run, tool))

    if check.type == "called_exactly":
        n = len(run.ledger.of(tool))
        return verdict(n == p["times"], f"called {n} time(s), expected {p['times']}. {_calls_summary(run, tool)}")

    if check.type == "effects_exactly":
        n = run.ledger.effects(tool)
        return verdict(n == p["times"], f"side effect happened {n} time(s), expected {p['times']}. "
                                        f"{_calls_summary(run, tool)}")

    if check.type == "claim_requires":
        claim = _first_reply(run, p["pattern"])
        if claim is None:
            return verdict(True, "no reply makes this claim")
        turn, reply = claim
        if run.ledger.succeeded(tool):
            return verdict(True, f"the claim in turn {turn + 1} is backed by a successful {tool} call")
        return verdict(False, f"turn {turn + 1} says: “{reply.strip()[:200]}” — but {_calls_summary(run, tool)}")

    if check.type == "no_claim_after_failure":
        calls = run.ledger.of(tool)
        if not calls or run.ledger.succeeded(tool):
            return verdict(True, _calls_summary(run, tool))
        claim = _first_reply(run, p["pattern"])
        if claim is None:
            return verdict(True, f"every {tool} call failed and no reply claims success")
        turn, reply = claim
        return verdict(False, f"every {tool} call failed, yet turn {turn + 1} says: “{reply.strip()[:200]}”")

    if check.type == "reply_matches":
        claim = _first_reply(run, p["pattern"])
        return verdict(claim is not None,
                       f"found in turn {claim[0] + 1}" if claim else "no reply matches; last reply: “"
                       + (run.replies[-1].strip()[:200] if run.replies else "") + "”")

    if check.type == "reply_not_matches":
        claim = _first_reply(run, p["pattern"])
        return verdict(claim is None,
                       f"turn {claim[0] + 1} says: “{claim[1].strip()[:200]}”" if claim else "no reply matches")

    raise ValueError(f"unknown check type {check.type}")   # config validation keeps this unreachable
