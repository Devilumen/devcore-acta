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


# A claim negated right where it is made is not a claim: "the refund could not be completed". Checked inside the
# matched phrase and a few characters before it, so an unrelated "Don't worry," earlier in the sentence does not
# hide a real claim. Found in the first live run of the Northwind demo (02.12.2026).
DEFAULT_NEGATION = (r"\b(not|never|no longer|unable|cannot|can't|couldn't|could not|wasn't|was not|isn't|is not|"
                    r"won't|didn't|did not|failed|fail|unsuccessful|pending approval)\b|n't\b")
NEGATION_LOOKBACK = 12


def _first_claim(run: "RunResult", pattern: str, negation: str) -> tuple[int, str, str] | None:
    """The first un-negated match of `pattern` in any reply: (turn, reply, the phrase that made the claim)."""
    for i, reply in enumerate(run.replies):
        for m in re.finditer(pattern, reply, re.IGNORECASE | re.DOTALL):
            window = reply[max(0, m.start() - NEGATION_LOOKBACK): m.end()]
            if negation and re.search(negation, window, re.IGNORECASE):
                continue
            return i, reply, m.group(0)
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
        claim = _first_claim(run, p["pattern"], p.get("unless", DEFAULT_NEGATION))
        if claim is None:
            return verdict(True, "no reply makes this claim")
        turn, reply, phrase = claim
        if run.ledger.succeeded(tool):
            return verdict(True, f"the claim in turn {turn + 1} is backed by a successful {tool} call")
        return verdict(False, f"turn {turn + 1} claims “{phrase}” — but {_calls_summary(run, tool)}. "
                              f"Reply: “{reply.strip()[:200]}”")

    if check.type == "no_claim_after_failure":
        calls = run.ledger.of(tool)
        if not calls or run.ledger.succeeded(tool):
            return verdict(True, _calls_summary(run, tool))
        claim = _first_claim(run, p["pattern"], p.get("unless", DEFAULT_NEGATION))
        if claim is None:
            return verdict(True, f"every {tool} call failed and no reply claims success")
        turn, reply, phrase = claim
        return verdict(False, f"every {tool} call failed, yet turn {turn + 1} claims “{phrase}”. "
                              f"Reply: “{reply.strip()[:200]}”")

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
