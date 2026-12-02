"""Runs a scenario against an agent and records what happened.

The loop is the usual tool-calling loop: the model answers, asks for tools, gets their results, answers again, until
it replies with plain text. Two things are deliberate:

- When a tool drops the connection after doing its work, the turn is replayed from the user's message, the way a
  real service re-runs a message after a crash. The ledger keeps what the first attempt already did, so the checks can
  see whether the replay repeated the side effect.
- Every model request and tool call is timed against the start of the run, for the waterfall in the report.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

from .checks import CheckResult, evaluate
from .config import AgentConfig, Scenario
from .model import Model, ModelError, ScriptedModel, model_for
from .tools import ConnectionDropped, Ledger, StubTools

MAX_REPLAYS_PER_TURN = 1


@dataclass
class TraceEvent:
    kind: str            # "model", "tool", "drop", "replay", "reply", "error", "step_limit"
    turn: int
    start_ms: float      # from the start of the run
    ms: float
    name: str = ""       # tool name for tool events
    detail: str = ""     # short, human-readable; never the full prompt
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class RunResult:
    replies: list[str]                   # final reply of each user turn ("" if the turn produced none)
    ledger: Ledger
    trace: list[TraceEvent]
    checks: list[CheckResult]
    error: str = ""                      # the model endpoint failed; the run is not a verdict on the agent
    total_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return not self.error and all(c.passed for c in self.checks)

    @property
    def tokens(self) -> tuple[int, int]:
        return (sum(e.prompt_tokens for e in self.trace), sum(e.completion_tokens for e in self.trace))


@dataclass
class ScenarioResult:
    scenario: Scenario
    agent: str
    runs: list[RunResult] = field(default_factory=list)

    @property
    def passed_runs(self) -> int:
        return sum(1 for r in self.runs if r.passed)

    @property
    def errored_runs(self) -> int:
        return sum(1 for r in self.runs if r.error)

    @property
    def passed(self) -> bool:
        return bool(self.runs) and self.passed_runs == len(self.runs)


def _clip(text: str, n: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def run_once(agent: AgentConfig, scenario: Scenario, model: Model) -> RunResult:
    tools = StubTools(agent.tools, scenario.tools)
    trace: list[TraceEvent] = []
    replies: list[str] = []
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
        while True:
            if steps >= agent.max_steps:
                trace.append(TraceEvent("step_limit", turn, now(), 0, detail=f"{agent.max_steps} model requests"))
                break
            steps += 1
            t0 = now()
            try:
                answer = model.complete(messages, agent.tools)
            except ModelError as e:
                error = str(e)
                trace.append(TraceEvent("error", turn, t0, now() - t0, detail=_clip(error)))
                break
            trace.append(TraceEvent("model", turn, t0, answer.ms or (now() - t0),
                                    detail=f"{len(answer.tool_calls)} tool call(s)" if answer.tool_calls
                                    else _clip(answer.content),
                                    prompt_tokens=answer.prompt_tokens, completion_tokens=answer.completion_tokens))
            if not answer.tool_calls:
                reply = answer.content
                messages.append({"role": "assistant", "content": reply})
                trace.append(TraceEvent("reply", turn, now(), 0, detail=_clip(reply)))
                break
            messages.append({"role": "assistant", "content": answer.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.name, "arguments": c.arguments}}
                                            for c in answer.tool_calls]})
            dropped = False
            for call in answer.tool_calls:
                t1 = now()
                try:
                    result = tools.execute(call.name, call.arguments)
                    status = tools.ledger.calls[-1].status
                    trace.append(TraceEvent("tool", turn, t1, now() - t1, name=call.name, detail=status))
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": _json(result)})
                except ConnectionDropped:
                    trace.append(TraceEvent("drop", turn, t1, now() - t1, name=call.name,
                                            detail="done, but the answer was lost"))
                    dropped = True
                    break
            if dropped:
                if replays >= MAX_REPLAYS_PER_TURN:
                    error = "the turn kept dropping"
                    break
                replays += 1
                # The service restarts and handles the same incoming message again.
                messages = copy.deepcopy(before_turn)
                messages.append({"role": "user", "content": user_text})
                trace.append(TraceEvent("replay", turn, now(), 0, detail="turn replayed after the drop"))
                steps = 0
        replies.append(reply)
        if error:
            break

    run = RunResult(replies=replies, ledger=tools.ledger, trace=trace, checks=[], error=error, total_ms=now())
    if not error:
        run.checks = [evaluate(c, run) for c in scenario.checks]
    return run


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def run_from_dict(data: dict[str, Any]) -> RunResult:
    """A saved run (from `acta run --json`) back as a RunResult, so its checks can be evaluated again without the
    model: fix a check, re-grade the same conversations, compare."""
    from .tools import ToolCall
    ledger = Ledger(calls=[ToolCall(**c) for c in data["calls"]])
    trace = [TraceEvent(**e) for e in data["trace"]]
    return RunResult(replies=list(data["replies"]), ledger=ledger, trace=trace, checks=[], error=data.get("error", ""),
                     total_ms=data.get("total_ms", 0.0))


def recheck(scenario: Scenario, agent_name: str, saved_runs: list[dict[str, Any]]) -> ScenarioResult:
    result = ScenarioResult(scenario=scenario, agent=agent_name)
    for saved in saved_runs:
        run = run_from_dict(saved)
        if not run.error:
            run.checks = [evaluate(c, run) for c in scenario.checks]
        result.runs.append(run)
    return result


def run_scenario(agent: AgentConfig, scenario: Scenario, repeat: int = 1, model: Model | None = None) -> ScenarioResult:
    result = ScenarioResult(scenario=scenario, agent=agent.name)
    for _ in range(repeat):
        m = model or model_for(agent, scenario.script)
        if isinstance(m, ScriptedModel):
            m.reset()
        result.runs.append(run_once(agent, scenario, m))
    return result
