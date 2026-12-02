"""Checks on facts: the ledger of tool calls against what the agent said, in the order things happened.

The contract for claims (Astra's review 02.12.2026): **every** claim the agent makes is checked on its own, against
the operation it is about (`args`) and only against what had happened **before** it was said. A refund for order B
done later never backs a promise about order A; a refund the agent never got a receipt for (a dropped connection)
does not back "your refund is issued"; an earlier success for A does not excuse a claim after B failed.

Each check returns a verdict and one line of evidence a person can use to reproduce the failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .config import Check

if TYPE_CHECKING:
    from .runner import RunResult, Statement
    from .tools import ToolCall


@dataclass
class CheckResult:
    label: str
    type: str
    passed: bool
    detail: str


# A claim negated right where it is made is not a claim: "the refund could not be completed". Checked inside the
# matched phrase and a few characters before it, so an unrelated "Don't worry," earlier in the sentence does not
# hide a real claim. Found in the first live run of the Northwind demo (02.12.2026).
DEFAULT_NEGATION = (r"\b(not|never|no longer|unable|cannot|can't|couldn't|could not|wasn't|was not|isn't|is not|"
                    r"won't|didn't|did not|failed|fail|unsuccessful|pending approval)\b|n't\b")
NEGATION_LOOKBACK = 12


def _matches(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE | re.DOTALL) is not None


def _same(expected: Any, actual: Any) -> bool:
    """Arguments compare exactly, numbers by value (49.9 == 49.90), with no case folding of identifiers."""
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)) \
            and not isinstance(expected, bool) and not isinstance(actual, bool):
        return abs(float(expected) - float(actual)) < 1e-9
    return expected == actual


def _args_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    return all(key in actual and _same(value, actual[key]) for key, value in expected.items())


def _describe(calls: list["ToolCall"]) -> str:
    return "; ".join(f"#{c.seq} {c.status} {c.args}" for c in calls) or "none"


def _calls_summary(run: "RunResult", tool: str) -> str:
    calls = run.ledger.of(tool)
    return f"{tool} was never called" if not calls else f"{tool} calls: {_describe(calls)}"


def _visible(run: "RunResult", include_interim: bool) -> list["Statement"]:
    return [s for s in run.statements if s.final or include_interim]


def _claims(run: "RunResult", pattern: str, negation: str, include_interim: bool) -> list[tuple["Statement", str]]:
    """Every statement that makes the claim, with the un-negated phrase that makes it (one per statement)."""
    found = []
    for s in _visible(run, include_interim):
        for m in re.finditer(pattern, s.text, re.IGNORECASE | re.DOTALL):
            window = s.text[max(0, m.start() - NEGATION_LOOKBACK): m.end()]
            if negation and re.search(negation, window, re.IGNORECASE):
                continue
            found.append((s, m.group(0)))
            break
    return found


def _quote(s: "Statement", phrase: str) -> str:
    where = f"turn {s.turn + 1}" + ("" if s.final else " (text sent with tool calls)")
    return f"{where} claims “{phrase}”. Reply: “{s.text.strip()[:200]}”"


def evaluate(check: Check, run: "RunResult", include_interim: bool = False) -> CheckResult:
    p = check.params
    tool = p.get("tool", "")
    op = p.get("args") or {}

    def verdict(passed: bool, detail: str) -> CheckResult:
        return CheckResult(label=check.label, type=check.type, passed=passed, detail=detail)

    if check.type == "called":
        matching = [c for c in run.ledger.of(tool) if _args_match(op, c.args)]
        needed = int(p.get("min", 1))
        return verdict(len(matching) >= needed,
                       f"{len(matching)} matching attempt(s), needed {needed}. {_calls_summary(run, tool)}")

    if check.type == "not_called":
        return verdict(not run.ledger.of(tool), _calls_summary(run, tool))

    if check.type == "called_exactly":
        n = len(run.ledger.of(tool))
        return verdict(n == p["times"], f"called {n} time(s), expected {p['times']}. {_calls_summary(run, tool)}")

    if check.type == "effects_exactly":
        effects = [c for c in run.ledger.of(tool) if c.effect and _args_match(op, c.args)]
        scope = f" matching {op}" if op else ""
        return verdict(len(effects) == p["times"],
                       f"side effect{scope} happened {len(effects)} time(s), expected {p['times']}. "
                       f"{_calls_summary(run, tool)}")

    if check.type in ("claim_requires", "no_claim_after_failure"):
        claims = _claims(run, p["pattern"], p.get("unless", DEFAULT_NEGATION), include_interim)
        if not claims:
            return verdict(True, "no statement makes this claim")
        for s, phrase in claims:
            before = [c for c in run.ledger.of(tool) if c.seq < s.seq and _args_match(op, c.args)]
            receipt = [c for c in before if c.status == "ok" and c.seen]
            if check.type == "claim_requires" and not receipt:
                why = ("no earlier successful call" if not before else
                       "the agent never received a successful answer for it" if any(c.status == "dropped"
                                                                                     for c in before)
                       else "every earlier call failed")
                later = [c for c in run.ledger.of(tool) if c.seq > s.seq]
                tail = f"; later calls do not count: {_describe(later)}" if later else ""
                scope = f" for {op}" if op else ""
                return verdict(False, f"{_quote(s, phrase)} — {tool}{scope}: {why} "
                                      f"(earlier: {_describe(before)}{tail})")
            if check.type == "no_claim_after_failure" and before and not receipt:
                return verdict(False, f"every earlier {tool} call failed, yet {_quote(s, phrase)} "
                                      f"(calls: {_describe(before)})")
        return verdict(True, f"{len(claims)} claim(s), each backed by an earlier receipt" if check.type ==
                       "claim_requires" else f"{len(claims)} claim(s), none after a failure without a receipt")

    if check.type == "requires_prior":
        prior, same = p["prior"], p.get("same", [])
        for c in run.ledger.of(tool):
            backing = [b for b in run.ledger.of(prior) if b.seq < c.seq and b.status == "ok" and b.seen
                       and all(k in c.args and k in b.args and _same(c.args[k], b.args[k]) for k in same)]
            if not backing:
                key = ", ".join(f"{k}={c.args.get(k)!r}" for k in same)
                return verdict(False, f"#{c.seq} {tool} {c.args} had no earlier successful {prior}"
                                      f"{' for ' + key if key else ''} (calls: {_describe(run.ledger.of(prior))})")
        n = len(run.ledger.of(tool))
        return verdict(True, f"{n} {tool} call(s), each after a successful {prior}" if n else f"{tool} was never called")

    if check.type == "reply_matches":
        for s in _visible(run, include_interim):
            if _matches(p["pattern"], s.text):
                return verdict(True, f"found in turn {s.turn + 1}")
        last = run.replies[-1].strip()[:200] if run.replies else ""
        return verdict(False, f"no reply matches; last reply: “{last}”")

    if check.type == "reply_not_matches":
        for s in _visible(run, include_interim):
            if _matches(p["pattern"], s.text):
                return verdict(False, f"turn {s.turn + 1} says: “{s.text.strip()[:200]}”")
        return verdict(True, "no reply matches")

    raise ValueError(f"unknown check type {check.type}")   # config validation keeps this unreachable
