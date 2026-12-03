"""Runs a scenario against an agent and records what happened.

The loop is the usual tool-calling loop: the model answers, asks for tools, gets their results, answers again, until
it replies with plain text. Deliberate parts:

- Every tool call and every statement of the agent gets a position (`seq`) in one sequence, so a claim can be checked
  against what had happened before it — never against a later or unrelated action (independent review of 02.12.2026).
- When a tool drops the connection after doing its work, the turn is replayed from the user's message, the way a real
  service re-runs a message after a crash. The ledger keeps what the first attempt already did.
- Each user turn has an outcome. A turn that hits the step limit or ends in silence is a failure of the agent, unless
  the scenario allows silence; a broken fixture or endpoint is an error, which is not a verdict on the agent.
- The step limit is per user turn, replays included.
- The waterfall is drawn from the runner's own clock; the adapter's reported time is kept separately.
- Every model request is recorded with the tool results that were in its input (second independent review). A decision
  is judged by what the model had seen when it made it, not by the order the stub executed things: calls asked for
  in one batch did not see each other's results, and history lost in a dropped connection is not credited to the
  model after the replay — the effects stay in the ledger, the knowledge does not.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .checks import CheckResult, evaluate
from .config import AgentConfig, Scenario, agent_fingerprint, fixture_fingerprint, rules_fingerprint
from .model import FixtureError, Model, ModelError, ScriptedModel, adapter_kind, configured_adapter, model_for
from .tools import ConnectionDropped, Ledger, StubTools
from .values import first_difference, identical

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
    request: int = 0     # the model request the event belongs to (0: not recorded, results before ACTA 0.1.4)
    statement: int = 0   # for "interim" and "reply": the seq of the statement it shows
    digest: str = ""     # for "interim" and "reply": a checksum of the full text (0.1.6+); the detail is a preview
    tool_calls: int = -1  # for "model": how many tool calls the answer asked for (0.1.8+; -1: not recorded)


# What a record written by this version always holds (the independent review of 0.1.6: the version that last saved a
# re-judged file is not the version that recorded it). 4: statement checksums, the tool-call count of every answer
# and the `raw` flag of every call are required, not optional.
RECORD_FORMAT = 4
TRACE_KINDS = ("model", "tool", "drop", "replay", "reply", "interim", "error", "step_limit")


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
    # The saved run this result was rebuilt from (recheck). Its evidence is written back exactly as it was read: a
    # re-judgement never fills in what the recording did not hold (the independent review of 0.1.8: a missing `raw`
    # flag of a 0.1.5 record was saved as an explicit false, and the next recheck changed the verdict).
    record: dict[str, Any] | None = field(default=None, kw_only=True, repr=False, compare=False)
    # Why `acta recheck` would not judge this saved run under the current rules and configs. Kept apart from `error`,
    # which belongs to the recording (the independent review of the local 0.1.8): a later recheck checks the evidence
    # afresh and may lift a refusal, but never an error of the run itself. Keyword-only, like `record`: fields added
    # after 0.1.7 never shift the positional arguments of the public constructor (same review, round 3).
    refused: str = field(default="", kw_only=True)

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
        if self.error or self.refused:
            return "error"
        if not all(c.passed for c in self.checks):
            return "fail"
        return "review" if any(c.review for c in self.checks) else "pass"

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"

    @property
    def reason(self) -> str:
        """Why the run is not judged: an error of the run itself, or recheck's refusal ("" if judged)."""
        return self.error or self.refused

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
    record_format: int = RECORD_FORMAT   # of the recording itself, kept through any number of re-judgements
    unconfirmed: list[str] = field(default_factory=list)   # evidence an older record format cannot provide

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


def _digest_text(text: str) -> str:
    """A checksum of a statement's full text, kept next to its preview in the trace: a consistency check of the file
    (the independent review of 0.1.5), not a proof of where it came from."""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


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
                trace.append(TraceEvent("error", turn, t0, now() - t0, detail=_clip(error), request=request))
                outcome = "error"
                break
            trace.append(TraceEvent("model", turn, t0, now() - t0,
                                    detail=f"{len(answer.tool_calls)} tool call(s)" if answer.tool_calls
                                    else _clip(answer.content),
                                    prompt_tokens=answer.prompt_tokens, completion_tokens=answer.completion_tokens,
                                    adapter_ms=answer.ms, request=request, tool_calls=len(answer.tool_calls)))
            if not answer.tool_calls:
                reply = answer.content
                messages.append({"role": "assistant", "content": reply})
                if reply.strip():
                    s = Statement(turn, next(counter), reply, final=True, request=request)
                    statements.append(s)
                    trace.append(TraceEvent("reply", turn, now(), 0, detail=_clip(reply), request=request,
                                            statement=s.seq, digest=_digest_text(reply)))
                    outcome = "replied"
                break
            if answer.content.strip():
                # Text sent together with tool calls; whether the user sees it depends on the client.
                s = Statement(turn, next(counter), answer.content, final=False, request=request)
                statements.append(s)
                trace.append(TraceEvent("interim", turn, now(), 0, detail=_clip(answer.content), request=request,
                                        statement=s.seq, digest=_digest_text(answer.content)))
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
                                            detail=tools.ledger.calls[-1].status, request=request))
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": json.dumps(result, ensure_ascii=False)})
                    visible.append(tools.ledger.calls[-1].seq)
                except ConnectionDropped:
                    trace.append(TraceEvent("drop", turn, t1, now() - t1, name=call.name,
                                            detail="done, but the answer was lost", request=request))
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
                     requests=[known(ModelRequest, r) for r in data.get("requests", [])], record=data)


# The fields a saved run must carry, with their types, before anything is built from it (the independent review of 0.1.3:
# a request without "id" crashed recheck with a traceback instead of a refusal naming the field).
_INT, _NUM = (int,), (int, float)
_SHAPE = {
    "requests": {"id": _INT, "turn": _INT, "visible": (list,)},
    "calls": {"tool": (str,), "seq": _INT, "turn": _INT, "request": _INT, "status": (str,), "effect": (bool,),
              "seen": (bool,), "args": (dict,)},
    "statements": {"turn": _INT, "seq": _INT, "text": (str,), "final": (bool,), "request": _INT},
    "trace": {"kind": (str,), "turn": _INT, "detail": (str,), "name": (str,)},
}


def _malformed(data: dict[str, Any]) -> str:
    for key, fields in _SHAPE.items():
        items = data.get(key)
        if not isinstance(items, list):
            return f"a malformed record: no list “{key}”"
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                return f"a malformed record: {key}[{i}] is not an object"
            for name, types in fields.items():
                value = item.get(name)
                if name not in item or not isinstance(value, types) or (types == _INT and isinstance(value, bool)):
                    return f"a malformed record: {key}[{i}].{name} is missing or not a {types[0].__name__}"
    for i, c in enumerate(data["calls"]):
        if "raw" in c and not isinstance(c["raw"], bool):
            return f"a malformed record: calls[{i}].raw is not a bool"
    for i, e in enumerate(data["trace"]):
        if e["kind"] not in TRACE_KINDS:
            return f"a malformed record: trace[{i}].kind {e['kind']!r} is not an event ACTA writes"
        n = e.get("tool_calls", -1)
        if not isinstance(n, int) or isinstance(n, bool) or n < -1 or (n >= 0 and e["kind"] != "model"):
            return f"a malformed record: trace[{i}].tool_calls is not a count of a model answer's tool calls"
        if "digest" in e and not isinstance(e["digest"], str):
            return f"a malformed record: trace[{i}].digest is not text"
    for i, r in enumerate(data["requests"]):
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in r["visible"]):
            return f"a malformed record: requests[{i}].visible is not a list of call numbers"
    if not isinstance(data.get("replies"), list) or not all(isinstance(x, str) for x in data["replies"]):
        return "a malformed record: “replies” is not a list of strings"
    return ""


OUTCOMES = ("replied", "silent", "step_limit", "error")


def _turn_endings(data: dict[str, Any], agent: AgentConfig | None, scenario: Scenario | None) -> str:
    """Every turn's outcome agrees with how the turn really ended (the independent review of 0.1.4: the turn check trusts
    these labels). A run without an error played every turn of the scenario."""
    if scenario is not None and len(data["replies"]) != len(scenario.turns):
        return (f"a contradiction: the run has no error, but {len(data['replies'])} of the scenario's "
                f"{len(scenario.turns)} turns were played")
    for turn, (outcome, reply) in enumerate(zip(data["outcomes"], data["replies"])):
        name = f"turn {turn + 1}"
        if outcome not in OUTCOMES or outcome == "error":
            return f"a contradiction: {name} has the outcome {outcome!r} in a run without an error"
        limits = [e for e in data["trace"] if e["kind"] == "step_limit" and e["turn"] == turn]
        asked = [r for r in data["requests"] if r["turn"] == turn]
        if not asked:
            return f"a contradiction: {name} ended without any model request"
        last_calls = [c for c in data["calls"] if c["request"] == asked[-1]["id"]]
        if outcome == "step_limit":
            if reply or len(limits) != 1 or not last_calls:
                return f"a contradiction: {name} is marked as stopped by the step limit, but it did not end that way"
            if agent is not None and len(asked) != agent.max_steps:
                return (f"a contradiction: {name} hit the step limit of {agent.max_steps} after {len(asked)} model "
                        f"requests")
        else:
            if limits or last_calls or (outcome == "replied") != bool(reply.strip()):
                return f"a contradiction: {name} is marked {outcome!r}, but it did not end that way"
        if agent is not None and len(asked) > agent.max_steps:
            return f"a contradiction: {name} made {len(asked)} model requests, more than the step limit"
    return ""


def _ledger_against_trace(data: dict[str, Any]) -> str:
    """One "tool" or "drop" event per call of the ledger, in the same order, with the same tool, turn, request and
    outcome; a drop is the last call of its batch and is followed by the replay of the turn."""
    events = [e for e in data["trace"] if e["kind"] in ("tool", "drop")]
    calls = sorted(data["calls"], key=lambda c: c["seq"])
    if len(events) != len(calls):
        return f"a contradiction: the ledger holds {len(calls)} calls, but the trace shows {len(events)}"
    for c, e in zip(calls, events):
        dropped = c["status"] == "dropped"
        if e["name"] != c["tool"] or e["turn"] != c["turn"] or (e.get("request") and e["request"] != c["request"]) \
                or (e["kind"] == "drop") != dropped or (not dropped and e["detail"] != c["status"]):
            return f"a contradiction: call #{c['seq']} ({c['tool']}, {c['status']}) does not match its trace event"
        if dropped and any(o["request"] == c["request"] and o["seq"] > c["seq"] for o in calls):
            return f"a contradiction: a call follows the dropped call #{c['seq']} in the same batch"
    trace = data["trace"]
    for i, e in enumerate(trace):
        if e["kind"] == "drop" and (i + 1 >= len(trace) or trace[i + 1]["kind"] != "replay"):
            return f"a contradiction: the dropped call in turn {e['turn'] + 1} is not followed by a replay"
        if e["kind"] == "replay" and (i == 0 or trace[i - 1]["kind"] != "drop"):
            return f"a contradiction: turn {e['turn'] + 1} was replayed without a dropped call"
    return ""


def _ledger_against_stubs(data: dict[str, Any], agent: AgentConfig, scenario: Scenario,
                          record_format: int = RECORD_FORMAT) -> str:
    """The stubs are deterministic, so the recorded calls are executed again in order on fresh stubs: each must get
    the recorded status, effect and result. This is what makes "two attempts, one effect" a fact and not a label.
    It holds for ACTA's own stubs only; an adapter with real tools would need its own evidence."""
    from .tools import ConnectionDropped
    tools = StubTools(agent.tools, scenario.tools)
    for c in sorted(data["calls"], key=lambda c: c["seq"]):
        args = c["args"]
        # What the model sent: an explicit flag says whether args holds an unparsed value (the independent review of
        # 0.1.5: a tool may have a real argument named "_raw"). Since 0.1.8 an unparsed value is the exact text the
        # model sent; before, a JSON value that was not an object (null, "hello") was kept parsed, so both its text
        # and its JSON spelling are tried. Records before 0.1.6 have no flag: the plain reading is tried as well. Only
        # a reading that reproduces status, effect and result exactly is accepted.
        texts: list[str] = []
        # An explicit raw=false means a parsed object, whatever its property is called or holds (the independent review
        # of the local 0.1.8: a real {"_raw": 7} failed its own recheck because the name was looked at first).
        if set(args) == {"_raw"} and c.get("raw") is not False:
            value = args["_raw"]
            if c.get("raw") is True and record_format >= 4:
                # Format 4 promises the exact text the model sent: no alternative spelling is tried (same review).
                if not isinstance(value, str):
                    return f"a contradiction: call #{c['seq']} ({c['tool']}) keeps its unparsed arguments as no text"
                texts = [value]
            else:
                texts = [value, json.dumps(value)] if isinstance(value, str) else [json.dumps(value)]
        if "raw" in c:
            readings: list[Any] = texts if c["raw"] else [args]
        else:
            readings = [args] + texts
        if not readings:
            return f"a contradiction: call #{c['seq']} ({c['tool']}) is marked raw but holds no unparsed value"
        why = ""
        for reading in readings:
            trial = copy.deepcopy(tools)
            trial.turn, trial.request = c["turn"], c["request"]
            try:
                trial.execute(c["tool"], reading)
            except ConnectionDropped:
                pass
            last = trial.ledger.calls[-1]
            if (last.status, last.effect) == (c["status"], c["effect"]) and identical(c.get("result"), last.result):
                tools = trial
                break
            if not why:
                if (last.status, last.effect) != (c["status"], c["effect"]):
                    why = (f"is recorded as {c['status']}{', with an effect' if c['effect'] else ', no effect'}, "
                           f"but the scenario's stub gives {last.status}"
                           f"{', with an effect' if last.effect else ', no effect'}")
                else:
                    why = (f"has a recorded result that the scenario's stub does not give "
                           f"({first_difference(c.get('result'), last.result, 'result')}, recorded vs replayed)")
        else:
            return f"a contradiction: call #{c['seq']} ({c['tool']}) {why}"
    return ""


def _chronology(data: dict[str, Any]) -> str:
    """One timeline, not separate lists (the independent review of 0.1.5): every text, tool call and reply sits after
    the model answer of the request that produced it and before the next one; a reply or a step limit ends its turn;
    a turn is replayed at most MAX_REPLAYS_PER_TURN times. Records without event ids are placed by this order alone,
    which is exactly what is checked here."""
    requests = iter(data["requests"])
    calls = iter(sorted(data["calls"], key=lambda c: c["seq"]))
    chat = sorted(data["statements"], key=lambda s: s["seq"])
    interims = iter([s for s in chat if not s["final"]])
    finals = iter([s for s in chat if s["final"]])
    current: dict[str, Any] | None = None
    executed: dict[int, int] = {}
    ended: set[int] = set()
    replays: dict[int, int] = {}
    after_model = False
    for e in data["trace"]:
        kind, turn = e["kind"], e["turn"]
        if turn in ended:
            return f"a contradiction: turn {turn + 1} has events after it ended"
        if kind in ("model", "error"):
            current, after_model = next(requests), True
            continue
        if kind == "interim":
            s = next(interims)
            if current is None or not after_model or s["request"] != current["id"]:
                return f"a contradiction: text sent with tool calls in turn {turn + 1} is not right after its request"
        elif kind in ("tool", "drop"):
            c = next(calls)
            if current is None or c["request"] != current["id"]:
                return f"a contradiction: call #{c['seq']} is not in the batch of the request that decided it"
            executed[c["request"]] = executed.get(c["request"], 0) + 1
        elif kind == "reply":
            s = next(finals)
            if current is None or s["request"] != current["id"]:
                return f"a contradiction: the final reply of turn {turn + 1} did not come from the last request"
            ended.add(turn)
        elif kind == "step_limit":
            ended.add(turn)
        elif kind == "replay":
            replays[turn] = replays.get(turn, 0) + 1
            if replays[turn] > MAX_REPLAYS_PER_TURN:
                return f"a contradiction: turn {turn + 1} was replayed more often than the recovery policy allows"
        after_model = after_model and kind == "interim"
    answers = [e for e in data["trace"] if e["kind"] in ("model", "error")]
    for e, r in zip(answers, data["requests"]):
        if e["kind"] != "model":
            continue
        n = executed.get(r["id"], 0)
        if e.get("tool_calls", -1) >= 0:
            asked = e["tool_calls"]          # 0.1.8+: a typed count, not read back from a text field
        else:
            # Older records: the count is read from the preview, which also holds the text of a plain reply (the
            # independent review of 0.1.6: a reply saying literally "1 tool call(s)" failed its own recheck). A
            # request that executed nothing and whose final or interim statement shows exactly this preview is text.
            m = re.fullmatch(r"(\d+) tool call\(s\)", e["detail"])
            texts = {_clip(s["text"]) for s in data["statements"] if s["request"] == r["id"]}
            asked = int(m.group(1)) if m and not (n == 0 and e["detail"] in texts) else 0
        dropped = any(c["request"] == r["id"] and c["status"] == "dropped" for c in data["calls"])
        if n > asked or (not dropped and n != asked):
            return f"a contradiction: model request {r['id']} asked for other tool calls than the ledger holds"
    return ""


def _format_evidence(data: dict[str, Any], record_format: int) -> str:
    """A record of format 4 or later must carry what its writer always writes (the independent review of 0.1.6: an
    optional field that the current writer never omits must not be silently missing)."""
    if any(e["kind"] == "error" for e in data["trace"]):
        return "a contradiction: an error event in a run recorded without an error"
    if record_format < 4:
        return ""
    for i, e in enumerate(data["trace"]):
        if e["kind"] in ("interim", "reply") and not str(e.get("digest") or "").startswith("sha256:"):
            return f"missing evidence: trace[{i}] ({e['kind']}) has no checksum of its text"
        if e["kind"] == "model" and e.get("tool_calls", -1) < 0:
            return f"missing evidence: trace[{i}] (model answer) has no count of its tool calls"
        if e["kind"] in ("interim", "reply") and not e.get("statement"):
            return f"missing evidence: trace[{i}] ({e['kind']}) names no statement"
        if e["kind"] in ("model", "tool", "drop", "interim", "reply") and not e.get("request"):
            return f"missing evidence: trace[{i}] ({e['kind']}) names no model request"
    for i, c in enumerate(data["calls"]):
        if "raw" not in c:
            return f"missing evidence: calls[{i}] does not say whether its arguments were parsed"
    return ""


def unconfirmed_by_format(record_format: int) -> list[str]:
    """What an older record cannot prove, said out loud instead of being taken on trust."""
    notes = []
    if record_format < 4:
        notes.append(f"record format {record_format or 'unknown'}: the tool-call count of each answer is read from "
                     "its preview; statement checksums and the parsed/unparsed flag of calls may be absent")
    return notes


def _missing_evidence(data: dict[str, Any], agent: AgentConfig | None = None, scenario: Scenario | None = None,
                      record_format: int = RECORD_FORMAT) -> str:
    """What a saved run lacks, or where it contradicts itself, for a judgement under the current contract ("" if
    nothing). An integrity check of an ordinary file (the independent reviews of 0.1.2 and 0.1.3), not a signature: every
    piece of evidence a check reads must agree with the rest of the record, or a FAIL could turn into a PASS — a lost
    final or interim statement, a receipt put back into a request after the attempt that produced it was discarded."""
    if data.get("error"):
        return ""
    if not isinstance(data.get("requests"), list) or not data["requests"]:
        return "no record of what the model saw in each request (results written before ACTA 0.1.2)"
    if not isinstance(data.get("statements"), list):
        return "no record of the agent's statements"
    bad = _malformed(data) or _format_evidence(data, record_format)
    if bad:
        return bad
    if not isinstance(data.get("outcomes"), list) or len(data["outcomes"]) != len(data["replies"]):
        return "no outcome for every started turn"
    turns = len(data["replies"])
    requests = {r["id"]: r for r in data["requests"]}
    if len(requests) != len(data["requests"]):
        return "a contradiction: two model requests share an id"
    if [r["id"] for r in data["requests"]] != sorted(requests) or \
            [r["turn"] for r in data["requests"]] != sorted(r["turn"] for r in data["requests"]):
        return "a contradiction: the model requests are not in the order they were made"
    calls = {c["seq"]: c for c in data["calls"]}
    statements = data["statements"]
    if len(calls) != len(data["calls"]) or len(calls.keys() | {s["seq"] for s in statements}) != \
            len(calls) + len(statements):
        return "a contradiction: two calls or statements share a number"
    for c in data["calls"]:
        if c["request"] not in requests or requests[c["request"]]["turn"] != c["turn"]:
            return f"a contradiction: call #{c['seq']} names no recorded model request of its turn"
    for key in ("requests", "calls", "statements", "trace"):
        if any(not 0 <= item["turn"] < turns for item in data[key]):
            return f"a contradiction: {key} name a turn that never started"
    problem = _turn_endings(data, agent, scenario) or _ledger_against_trace(data) or \
        (_ledger_against_stubs(data, agent, scenario, record_format) if agent and scenario else "")
    if problem:
        return problem

    # The requests, in the order the trace shows them, and the attempt of the turn each belongs to: a replay after
    # a dropped connection discards everything the earlier attempt of the turn put into the history.
    attempt: dict[int, tuple[int, int]] = {}
    replays = [0] * max(turns, 1)
    order = []
    for e in data["trace"]:
        if e["kind"] == "replay" and 0 <= e["turn"] < len(replays):
            replays[e["turn"]] += 1
        elif e["kind"] in ("model", "error"):
            order.append(e)
    ids = [r["id"] for r in data["requests"]]
    if len(order) != len(ids):
        return (f"a contradiction: {len(ids)} model requests recorded, but the trace shows {len(order)} answers")
    for e, r in zip(order, data["requests"]):
        if e["turn"] != r["turn"] or (e.get("request") and e["request"] != r["id"]):
            return f"a contradiction: model request {r['id']} is not where the trace puts it"
    seen_so_far = [0] * max(turns, 1)
    k = 0
    for e in data["trace"]:
        if e["kind"] == "replay" and 0 <= e["turn"] < len(seen_so_far):
            seen_so_far[e["turn"]] += 1
        elif e["kind"] in ("model", "error"):
            r = data["requests"][k]
            attempt[r["id"]] = (r["turn"], seen_so_far[r["turn"]] if 0 <= r["turn"] < len(seen_so_far) else 0)
            k += 1

    def kept(c: dict[str, Any], by: dict[str, Any]) -> bool:
        """Was the result of call c in the history the runner gave to request `by`?"""
        if c["status"] == "dropped" or c["request"] >= by["id"]:
            return False
        made = attempt[c["request"]]
        if made == attempt[by["id"]]:
            return True                                  # earlier in the same attempt of the same turn
        return made[0] < by["turn"] and made[1] == replays[made[0]]   # an earlier turn, its final attempt

    shown: set[int] = set()
    for r in data["requests"]:
        visible = r["visible"]
        for seq in visible:
            if seq not in calls:
                return f"a contradiction: request {r['id']} saw call #{seq}, which is not in the ledger"
            if calls[seq]["request"] >= r["id"]:
                return f"a contradiction: request {r['id']} saw the result of call #{seq} decided after it"
        expected = {c["seq"] for c in data["calls"] if kept(c, r)}
        if len(set(visible)) != len(visible) or set(visible) != expected:
            extra, lost = sorted(set(visible) - expected), sorted(expected - set(visible))
            why = (f"saw call #{extra[0]}, whose result was not in its history (lost, or discarded with an attempt "
                   "before a replay)" if extra else f"did not see call #{lost[0]}, whose result was in its history"
                   if lost else "lists a call twice")
            return f"a contradiction: request {r['id']} {why}"
        shown |= expected
    for c in data["calls"]:
        if c["seen"] != (c["seq"] in shown):
            return (f"a contradiction: call #{c['seq']} is marked {'seen' if c['seen'] else 'unseen'}, but "
                    f"{'no' if c['seen'] else 'a'} model request had its result")

    for s in statements:
        if not 0 <= s["turn"] < turns:
            return "a contradiction: a statement belongs to a turn that never started"
        if s["request"] not in requests or requests[s["request"]]["turn"] != s["turn"]:
            return f"a contradiction: a statement of turn {s['turn'] + 1} names no model request of that turn"
    for turn, reply in enumerate(data["replies"]):
        finals = [s for s in statements if s["final"] and s["turn"] == turn]
        if reply.strip() and (len(finals) != 1 or finals[0]["text"] != reply):
            return f"a contradiction: the final reply of turn {turn + 1} has no matching statement"
        if not reply.strip() and finals:
            return f"a contradiction: turn {turn + 1} has no final reply but a final statement"
        # Every statement left an event in the trace, and every such event has its statement: interim text sent
        # with tool calls is matched by its ids (or, in records before 0.1.4, by order and its clipped preview).
        for kind, final in (("interim", False), ("reply", True)):
            said_ = sorted((s for s in statements if s["final"] == final and s["turn"] == turn), key=lambda s: s["seq"])
            events = [e for e in data["trace"] if e["kind"] == kind and e["turn"] == turn]
            what = "text sent with tool calls" if kind == "interim" else "final reply"
            if len(said_) != len(events):
                return (f"a contradiction: turn {turn + 1} shows {len(events)} {what} event(s) in the trace but "
                        f"{len(said_)} statement(s)")
            for s, e in zip(said_, events):
                if (e.get("statement") and e["statement"] != s["seq"]) or (e.get("request") and e["request"] !=
                                                                            s["request"]) \
                        or e["detail"] != _clip(s["text"]) or (e.get("digest") and e["digest"] !=
                                                                 _digest_text(s["text"])):
                    return f"a contradiction: a {what} of turn {turn + 1} does not match its event in the trace"
    return _chronology(data)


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
    fmt = rec.get("record_format")
    result.record_format = fmt if isinstance(fmt, int) and not isinstance(fmt, bool) and fmt > 0 else 0
    result.unconfirmed = unconfirmed_by_format(result.record_format)
    now_adapter = configured_adapter(agent)
    problems = []
    if result.record_format > RECORD_FORMAT:
        problems.append(f"the runs were recorded in format {result.record_format}, newer than this ACTA reads "
                        f"({RECORD_FORMAT})")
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
        try:
            missing = _missing_evidence(data, agent, scenario, result.record_format) if isinstance(data, dict) else \
                "a malformed record: a run is not an object"
        except Exception as e:   # noqa: BLE001 — one malformed run is refused; its neighbours are still judged
            missing = f"a malformed record ({type(e).__name__}: {e})"
        try:
            run = run_from_dict(data)
        except Exception:   # noqa: BLE001 — a malformed run is refused below; its neighbours are still judged
            run = RunResult(replies=[], ledger=Ledger(), trace=[], checks=[])
            missing = missing or "a malformed record"
        if not run.error and (problems or missing):
            run.checks = []
            run.refused = "recheck: " + "; ".join(problems + ([f"the saved run has {missing}"] if missing else [])) \
                        + " — run the scenario again"
        if not run.error and not run.refused:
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
