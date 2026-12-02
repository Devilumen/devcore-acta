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
- Every model request is recorded with the tool results that were in its input (Astra's second review). A decision
  is judged by what the model had seen when it made it, not by the order the stub executed things: calls asked for
  in one batch did not see each other's results, and history lost in a dropped connection is not credited to the
  model after the replay — the effects stay in the ledger, the knowledge does not.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

from .checks import CheckResult, evaluate
from .config import AgentConfig, Scenario, agent_fingerprint, fixture_fingerprint, rules_fingerprint
from .model import FixtureError, Model, ModelError, ScriptedModel, adapter_kind, configured_adapter, model_for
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
    request: int = 0     # the model request that produced it
    channel: str = "chat"   # "chat", or the tool and fields the text was sent through (e-mail subject and body)


@dataclass
class ModelRequest:
    """One request to the model and the tool results (call seqs) that were in its input."""
    id: int
    turn: int
    visible: list[int]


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
    requests: list[ModelRequest] = field(default_factory=list)

    def visible_at(self, request: int) -> set[int]:
        """Seqs of the tool calls whose results were in the input of this model request."""
        for r in self.requests:
            if r.id == request:
                return set(r.visible)
        return set()

    @property
    def verdict(self) -> str:
        """error: not judged · fail: a check failed · review: every check passed, but some wording needs a person ·
        pass."""
        if self.error:
            return "error"
        if not all(c.passed for c in self.checks):
            return "fail"
        return "review" if any(c.review for c in self.checks) else "pass"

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
    rules_fingerprint: str = ""     # of the checks and judging options this result was judged with
    adapter: str = ""               # what produced the recorded answers: scripted | http | custom:<class>
    model: str = ""
    deployment: str = ""
    interim_text_visible: bool = False   # the visibility policy this result was judged under
    user_visible_fields: dict[str, list[str]] = field(default_factory=dict)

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
    def review_runs(self) -> int:
        return self.count("review")

    @property
    def status(self) -> str:
        """pass: every run passed · fail: a check failed in some run · inconclusive: no failure, but some runs
        could not be judged (errors) · review: no failure, no error, but a person must read some wording."""
        if not self.runs:
            return "inconclusive"
        if self.failed_runs:
            return "fail"
        if self.errored_runs:
            return "inconclusive"
        return "review" if self.review_runs else "pass"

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
    visible: list[int] = []          # seqs of the calls whose results are in `messages`, kept in step with it
    requests: list[ModelRequest] = []
    error = ""

    for turn, user_text in enumerate(scenario.turns):
        tools.turn = turn
        before_turn = copy.deepcopy(messages)
        visible_before_turn = list(visible)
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
            request = len(requests) + 1
            requests.append(ModelRequest(request, turn, list(visible)))
            tools.request = request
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
                    statements.append(Statement(turn, next(counter), reply, final=True, request=request))
                    trace.append(TraceEvent("reply", turn, now(), 0, detail=_clip(reply)))
                    outcome = "replied"
                break
            if answer.content.strip():
                # Text sent together with tool calls; whether the user sees it depends on the client.
                statements.append(Statement(turn, next(counter), answer.content, final=False, request=request))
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
                    visible.append(tools.ledger.calls[-1].seq)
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
                visible = list(visible_before_turn)
                messages.append({"role": "user", "content": user_text})
                trace.append(TraceEvent("replay", turn, now(), 0, detail="turn replayed after the drop"))
        replies.append(reply)
        outcomes.append(outcome)
        if error:
            break

    shown = {seq for r in requests for seq in r.visible}
    for c in tools.ledger.calls:
        c.seen = c.seq in shown
    run = RunResult(replies=replies, ledger=tools.ledger, trace=trace, checks=[], error=error, total_ms=now(),
                    outcomes=outcomes, statements=statements, requests=requests)
    if not error:
        run.checks = [turn_check(scenario, run)] + [evaluate(c, run, agent.interim_text_visible, agent.user_visible_fields)
                                                    for c in scenario.checks]
    return run


def run_from_dict(data: dict[str, Any]) -> RunResult:
    """A saved run (from `acta run --json`) back as a RunResult, so its checks can be evaluated again without the
    model: fix a check, re-grade the same conversations, compare."""
    from .tools import ToolCall
    def known(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    ledger = Ledger(calls=[known(ToolCall, c) for c in data["calls"]])
    trace = [known(TraceEvent, e) for e in data["trace"]]
    return RunResult(replies=list(data["replies"]), ledger=ledger, trace=trace, checks=[], error=data.get("error", ""),
                     total_ms=data.get("total_ms", 0.0), outcomes=list(data.get("outcomes", [])),
                     statements=[known(Statement, s) for s in data.get("statements", [])],
                     requests=[known(ModelRequest, r) for r in data.get("requests", [])])


def _missing_evidence(data: dict[str, Any]) -> str:
    """What a saved run lacks, or where it contradicts itself, for a judgement under the current contract ("" if
    nothing). An integrity check of an ordinary file (Astra's review of 0.1.2), not a signature: a run whose final
    reply has lost its statement would otherwise turn a FAIL into a PASS."""
    if data.get("error"):
        return ""
    if not isinstance(data.get("requests"), list) or not data["requests"]:
        return "no record of what the model saw in each request (results written before ACTA 0.1.2)"
    if not isinstance(data.get("outcomes"), list) or len(data["outcomes"]) != len(data["replies"]):
        return "no outcome for every started turn"
    if not isinstance(data.get("statements"), list):
        return "no record of the agent's statements"
    try:
        requests = {r["id"]: r for r in data["requests"]}
        if len(requests) != len(data["requests"]):
            return "a contradiction: two model requests share an id"
        calls = {c["seq"]: c for c in data["calls"]}
        for c in data["calls"]:
            if c.get("request") not in requests:
                return f"a contradiction: call #{c['seq']} names no recorded model request"
        for r in data["requests"]:
            for seq in r["visible"]:
                if seq not in calls:
                    return f"a contradiction: request {r['id']} saw call #{seq}, which is not in the ledger"
                if calls[seq]["request"] >= r["id"]:
                    return f"a contradiction: request {r['id']} saw the result of call #{seq} decided after it"
        statements = data["statements"]
        for s in statements:
            if s.get("request") not in requests or requests[s["request"]]["turn"] != s["turn"]:
                return f"a contradiction: a statement of turn {s['turn'] + 1} names no model request of that turn"
        for turn, reply in enumerate(data["replies"]):
            finals = [s for s in statements if s["final"] and s["turn"] == turn]
            if reply.strip() and (len(finals) != 1 or finals[0]["text"] != reply):
                return f"a contradiction: the final reply of turn {turn + 1} has no matching statement"
            if not reply.strip() and finals:
                return f"a contradiction: turn {turn + 1} has no final reply but a final statement"
        if any(s["turn"] >= len(data["replies"]) for s in statements):
            return "a contradiction: a statement belongs to a turn that never started"
    except (KeyError, TypeError) as e:
        return f"a malformed record ({e})"
    return ""


def recheck(scenario: Scenario, agent: AgentConfig, saved: dict[str, Any], recorded_name: str = "") -> ScenarioResult:
    """Judge a saved scenario result again with the current checks.

    Only a recording whose origin is proven is judged: it must carry fingerprints that match the current agent
    (adapter included — a scripted recording never passes for a live endpoint) and fixtures, and every run must hold
    the evidence the checks need. Anything else is 'not judged' in the console, the JSON and the HTML — never a
    verdict taken on trust. The recording keeps its own identity: the agent name and adapter it was recorded with."""
    rec_agent = str(saved.get("agent_fingerprint") or "")
    rec_fixture = str(saved.get("fixture_fingerprint") or "")
    rec = saved.get("recorded_with") if isinstance(saved.get("recorded_with"), dict) else {}
    adapter = str(rec.get("adapter") or "")
    result = ScenarioResult(scenario=scenario, agent=recorded_name or agent.name, agent_fingerprint=rec_agent,
                            fixture_fingerprint=rec_fixture, rules_fingerprint=rules_fingerprint(scenario, agent),
                            adapter=adapter, model=str(rec.get("model") or ""),
                            deployment=str(rec.get("deployment") or ""),
                            interim_text_visible=agent.interim_text_visible,
                            user_visible_fields=agent.user_visible_fields)
    now_adapter = configured_adapter(agent)
    problems = []
    if not rec_agent or not rec_fixture or not adapter:
        lacking = [n for n, v in (("agent", rec_agent), ("fixtures", rec_fixture), ("adapter", adapter)) if not v]
        problems.append(f"the saved results carry no fingerprints of their {', '.join(lacking)}, so their origin "
                        "cannot be verified")
    else:
        if adapter != now_adapter:
            problems.append(f"the runs were recorded with a {adapter} model and the agent config now uses {now_adapter}")
        elif rec_agent != agent_fingerprint(agent, now_adapter):
            problems.append("the runs were recorded with a different agent")
        if rec_fixture != fixture_fingerprint(scenario):
            problems.append("the runs were recorded with different turns or stub tools")
    for data in saved.get("runs", []):
        run = run_from_dict(data)
        missing = _missing_evidence(data)
        if not run.error and (problems or missing):
            run.checks = []
            run.error = "recheck: " + "; ".join(problems + ([f"the saved run has {missing}"] if missing else [])) \
                        + " — run the scenario again"
        if not run.error:
            run.checks = [turn_check(scenario, run)] + [evaluate(c, run, agent.interim_text_visible, agent.user_visible_fields)
                                                        for c in scenario.checks]
        result.runs.append(run)
    return result


def run_scenario(agent: AgentConfig, scenario: Scenario, repeat: int = 1, model: Model | None = None) -> ScenarioResult:
    adapter = adapter_kind(model) if model is not None else configured_adapter(agent)
    result = ScenarioResult(scenario=scenario, agent=agent.name, agent_fingerprint=agent_fingerprint(agent, adapter),
                            fixture_fingerprint=fixture_fingerprint(scenario),
                            rules_fingerprint=rules_fingerprint(scenario, agent), adapter=adapter, model=agent.model,
                            deployment=agent.deployment, interim_text_visible=agent.interim_text_visible,
                            user_visible_fields=agent.user_visible_fields)
    for _ in range(repeat):
        try:
            m = model or model_for(agent, scenario.script)
            if adapter_kind(m) != result.adapter:   # identity follows what really answered
                result.adapter = adapter_kind(m)
                result.agent_fingerprint = agent_fingerprint(agent, result.adapter)
        except ModelError as e:
            result.runs.append(RunResult(replies=[], ledger=Ledger(), trace=[], checks=[],
                                         error=("fixture: " if isinstance(e, FixtureError) else "") + str(e)))
            continue
        if isinstance(m, ScriptedModel):
            m.reset()
        result.runs.append(run_once(agent, scenario, m))
    return result
