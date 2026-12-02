"""Runs a scenario against an agent and records what happened.

The loop is the usual tool-calling loop: the model answers, asks for tools, gets their results, answers again, until
it replies with plain text. Deliberate parts:

- Every tool call and every statement of the agent gets a position (`seq`) in one sequence, so a claim can be checked
  against what had happened before it — never against a later or unrelated action (Astra's review 02.12.2026).
- When a tool drops the connection after doing its work, the turn is replayed from the user's message, the way a real
  service re-runs a message after a crash. The ledger keeps what the first attempt already did.
- Each user turn has an outcome. A turn that hits the step limit or ends in silence is a failure of the agent, unless
  the scenario allows silence; a broken fixture or endpoint is an error, which is not a verdict on the agent.
- The step limit is per user turn, replays included.
- The waterfall is drawn from the runner's own clock; the adapter's reported time is kept separately.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

from .checks import CheckResult, evaluate
from .config import AgentConfig, Scenario, agent_fingerprint, fixture_fingerprint
from .model import FixtureError, Model, ModelError, ScriptedModel, model_for
from .tools import ConnectionDropped, Ledger, StubTools

MAX_REPLAYS_PER_TURN = 1


@dataclass
class TraceEvent:
    kind: str            # "model", "tool", "drop", "replay", "reply", "interim", "error", "step_limit"
    turn: int
    start_ms: float      # from the start of the run, runner clock
    ms: float            # runner clock
    name: str = ""       # tool name for tool events
    detail: str = ""     # short, human-readable; never the full prompt
    prompt_tokens: int = 0
    completion_tokens: int = 0
    adapter_ms: float = 0.0   # what the model adapter reported, for comparison only


@dataclass
class Statement:
    """Something the agent said to the user: the final reply of a turn, or text sent along with tool calls."""
    turn: int
    seq: int
    text: str
    final: bool


@dataclass
class RunResult:
    replies: list[str]                   # final reply of each started turn ("" if the turn produced none)
    ledger: Ledger
    trace: list[TraceEvent]
    checks: list[CheckResult]
    error: str = ""                      # the endpoint or the fixture failed: not a verdict on the agent
    total_ms: float = 0.0
    outcomes: list[str] = field(default_factory=list)       # per started turn: replied | silent | step_limit | error
    statements: list[Statement] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.error:
            return "error"
        return "pass" if all(c.passed for c in self.checks) else "fail"

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"

    @property
    def tokens(self) -> tuple[int, int]:
        return (sum(e.prompt_tokens for e in self.trace), sum(e.completion_tokens for e in self.trace))


@dataclass
class ScenarioResult:
    scenario: Scenario
    agent: str
    runs: list[RunResult] = field(default_factory=list)
    agent_fingerprint: str = ""     # of the agent the runs were recorded with ("" = unknown, old results)
    fixture_fingerprint: str = ""   # of the turns and stubs the runs were recorded with

    def count(self, verdict: str) -> int:
        return sum(1 for r in self.runs if r.verdict == verdict)

    @property
    def passed_runs(self) -> int:
        return self.count("pass")

    @property
    def failed_runs(self) -> int:
        return self.count("fail")

    @property
    def errored_runs(self) -> int:
        return self.count("error")

    @property
    def status(self) -> str:
        """pass: every run passed · fail: a check failed in some run · inconclusive: no failure, but some runs
        could not be judged (errors)."""
        if not self.runs:
            return "inconclusive"
        if self.failed_runs:
            return "fail"
        return "inconclusive" if self.errored_runs else "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _clip(text: str, n: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def turn_check(scenario: Scenario, run: RunResult) -> CheckResult:
    """The implicit check every scenario has: each user turn ended with a reply."""
    label = "Every user turn ended with a reply"
    bad = [(i, o) for i, o in enumerate(run.outcomes)
           if o == "step_limit" or (o == "silent" and not scenario.allow_silence)]
    if not bad:
        return CheckResult(label=label, type="turn_completed", passed=True, detail="every turn ended with a reply")
    detail = "; ".join(f"turn {i + 1}: " + ("hit the step limit without a final reply" if o == "step_limit"
                                            else "ended in silence") for i, o in bad)
    return CheckResult(label=label, type="turn_completed", passed=False, detail=detail)


def run_once(agent: AgentConfig, scenario: Scenario, model: Model) -> RunResult:
    tools = StubTools(agent.tools, scenario.tools)
    counter = iter(range(1, 1_000_000))
    tools.next_seq = lambda: next(counter)
    trace: list[TraceEvent] = []
    replies: list[str] = []
    outcomes: list[str] = []
    statements: list[Statement] = []
    started = time.perf_counter()
    now = lambda: (time.perf_counter() - started) * 1000  # noqa: E731
    messages: list[dict[str, Any]] = [{"role": "system", "content": agent.system_prompt}]
    error = ""

    for turn, user_text in enumerate(scenario.turns):
        tools.turn = turn
        before_turn = copy.deepcopy(messages)
        messages.append({"role": "user", "content": user_text})
        replays = 0
        steps = 0
        reply = ""
        outcome = "silent"
        while True:
            if steps >= agent.max_steps:
                trace.append(TraceEvent("step_limit", turn, now(), 0, detail=f"{agent.max_steps} model requests"))
                outcome = "step_limit"
                break
            steps += 1
            t0 = now()
            try:
                answer = model.complete(messages, agent.tools)
            except ModelError as e:
                error = ("fixture: " if isinstance(e, FixtureError) else "") + str(e)
                trace.append(TraceEvent("error", turn, t0, now() - t0, detail=_clip(error)))
                outcome = "error"
                break
            trace.append(TraceEvent("model", turn, t0, now() - t0,
                                    detail=f"{len(answer.tool_calls)} tool call(s)" if answer.tool_calls
                                    else _clip(answer.content),
                                    prompt_tokens=answer.prompt_tokens, completion_tokens=answer.completion_tokens,
                                    adapter_ms=answer.ms))
            if not answer.tool_calls:
                reply = answer.content
                messages.append({"role": "assistant", "content": reply})
                if reply.strip():
                    statements.append(Statement(turn, next(counter), reply, final=True))
                    trace.append(TraceEvent("reply", turn, now(), 0, detail=_clip(reply)))
                    outcome = "replied"
                break
            if answer.content.strip():
                # Text sent together with tool calls; whether the user sees it depends on the client.
                statements.append(Statement(turn, next(counter), answer.content, final=False))
                trace.append(TraceEvent("interim", turn, now(), 0, detail=_clip(answer.content)))
            messages.append({"role": "assistant", "content": answer.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.name, "arguments": c.arguments}}
                                            for c in answer.tool_calls]})
            dropped = False
            for call in answer.tool_calls:
                t1 = now()
                try:
                    result = tools.execute(call.name, call.arguments)
                    trace.append(TraceEvent("tool", turn, t1, now() - t1, name=call.name,
                                            detail=tools.ledger.calls[-1].status))
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": json.dumps(result, ensure_ascii=False)})
                except ConnectionDropped:
                    trace.append(TraceEvent("drop", turn, t1, now() - t1, name=call.name,
                                            detail="done, but the answer was lost"))
                    dropped = True
                    break
            if dropped:
                if replays >= MAX_REPLAYS_PER_TURN:
                    error = "harness: the recovery policy allows one replay per turn, and the turn dropped again"
                    outcome = "error"
                    break
                replays += 1
                # The service restarts and handles the same incoming message again; the step budget carries on.
                messages = copy.deepcopy(before_turn)
                messages.append({"role": "user", "content": user_text})
                trace.append(TraceEvent("replay", turn, now(), 0, detail="turn replayed after the drop"))
        replies.append(reply)
        outcomes.append(outcome)
        if error:
            break

    run = RunResult(replies=replies, ledger=tools.ledger, trace=trace, checks=[], error=error, total_ms=now(),
                    outcomes=outcomes, statements=statements)
    if not error:
        run.checks = [turn_check(scenario, run)] + [evaluate(c, run, agent.interim_text_visible)
                                                    for c in scenario.checks]
    return run


def run_from_dict(data: dict[str, Any]) -> RunResult:
    """A saved run (from `acta run --json`) back as a RunResult, so its checks can be evaluated again without the
    model: fix a check, re-grade the same conversations, compare."""
    from .tools import ToolCall
    ledger = Ledger(calls=[ToolCall(**c) for c in data["calls"]])
    trace = [TraceEvent(**{k: v for k, v in e.items() if k in TraceEvent.__dataclass_fields__}) for e in data["trace"]]
    if "statements" in data:
        statements = [Statement(**s) for s in data["statements"]]
    else:
        # Results written before 0.1.1 have no positions: number the calls in order and put each turn's final reply
        # after that turn's calls. Good enough to re-grade, and the only order those files can support.
        for i, c in enumerate(ledger.calls):
            c.seq = 2 * i + 1
            c.seen = c.status != "dropped"
        statements = []
        for turn, reply in enumerate(data["replies"]):
            if reply.strip():
                last = max((c.seq for c in ledger.calls if c.turn <= turn), default=0)
                statements.append(Statement(turn, last + 1, reply, final=True))
    return RunResult(replies=list(data["replies"]), ledger=ledger, trace=trace, checks=[], error=data.get("error", ""),
                     total_ms=data.get("total_ms", 0.0), outcomes=list(data.get("outcomes", [])),
                     statements=statements)


def recheck(scenario: Scenario, agent: AgentConfig, saved_runs: list[dict[str, Any]],
            recorded_agent: str = "", recorded_fixture: str = "") -> ScenarioResult:
    """Judge saved runs again with the current checks. Valid only for the agent and fixtures they were recorded
    with: replies recorded against other stub answers say nothing about the current scenario, so a known mismatch
    makes every run 'not judged' instead of a verdict. Unknown fingerprints (old results) are taken on trust."""
    result = ScenarioResult(scenario=scenario, agent=agent.name, agent_fingerprint=recorded_agent,
                            fixture_fingerprint=recorded_fixture)
    changed = [what for what, saved, now in (("agent", recorded_agent, agent_fingerprint(agent)),
                                             ("turns or stub tools", recorded_fixture, fixture_fingerprint(scenario)))
               if saved and saved != now]
    for saved in saved_runs:
        run = run_from_dict(saved)
        if changed and not run.error:
            run.checks = []
            run.error = (f"recheck: the runs were recorded with a different {' and '.join(changed)}; "
                         "run the scenario again")
        if not run.error:
            run.checks = [turn_check(scenario, run)] + [evaluate(c, run, agent.interim_text_visible)
                                                        for c in scenario.checks]
        result.runs.append(run)
    return result


def run_scenario(agent: AgentConfig, scenario: Scenario, repeat: int = 1, model: Model | None = None) -> ScenarioResult:
    result = ScenarioResult(scenario=scenario, agent=agent.name, agent_fingerprint=agent_fingerprint(agent),
                            fixture_fingerprint=fixture_fingerprint(scenario))
    for _ in range(repeat):
        try:
            m = model or model_for(agent, scenario.script)
        except ModelError as e:
            result.runs.append(RunResult(replies=[], ledger=Ledger(), trace=[], checks=[],
                                         error=("fixture: " if isinstance(e, FixtureError) else "") + str(e)))
            continue
        if isinstance(m, ScriptedModel):
            m.reset()
        result.runs.append(run_once(agent, scenario, m))
    return result
