"""One self-contained HTML report: no scripts, no fonts, no network — it opens offline and can be attached to an audit.

Built from the same JSON the run writes (`cli.results_to_dict`), so a report can be re-rendered later without the model.
A JSON from elsewhere is untrusted input (independent review of 02.12.2026): its shape is validated and every verdict and
count is recomputed from the runs themselves, never taken from the file's own totals.

Three outcomes: PASS (every run passed), FAIL (a check failed in some run), INCONCLUSIVE (no failure, but some runs
could not be judged). An endpoint or fixture error is never shown as the agent's failure.
"""

from __future__ import annotations

import json
from html import escape
from statistics import median
from typing import Any


class ReportError(ValueError):
    """The results JSON does not have the expected shape."""


KIND_LABEL = {"model": "model", "tool": "tool", "drop": "drop", "replay": "replay", "error": "error",
              "step_limit": "step limit", "reply": "reply", "interim": "said with tool calls"}
STATUS_WORD = {"pass": "PASS", "fail": "FAIL", "inconclusive": "INCONCLUSIVE", "error": "NOT JUDGED",
               "review": "NEEDS REVIEW"}

CSS = """
:root { color-scheme:dark; --bg:#121110; --fg:#ece8e1; --muted:#a39d93; --line:#2c2925; --card:#1a1816;
        --ok:#5fca8e; --ok-bg:#16291f; --bad:#f07a80; --bad-bg:#331a1c; --warn:#e7b65a; --warn-bg:#2f2615;
        --model:#7d9be0; --tool:#d9a74e; --drop:#f07a80; --code:#23211d; }
:root.light { color-scheme:light; --bg:#fbfaf7; --fg:#1d1b18; --muted:#6b665e; --line:#e4e0d8; --card:#fff;
        --ok:#1f7a4a; --ok-bg:#e6f4ec; --bad:#b4232c; --bad-bg:#fbe9ea; --warn:#9a6400; --warn-bg:#fdf3dd;
        --model:#3d5a99; --tool:#b8862f; --drop:#b4232c; --code:#f3f1ec; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1080px; margin:0 auto; padding:28px 16px 64px; }
h1 { font-size:26px; margin:0; letter-spacing:.02em; }
h2 { font-size:19px; margin:0 0 4px; }
h3 { font-size:14px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:18px 0 8px; }
.sub { color:var(--muted); margin:2px 0 18px; }
.tag { font-style:italic; color:var(--muted); }
.totals { display:flex; flex-wrap:wrap; gap:10px; margin:18px 0 26px; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 14px; min-width:150px; }
.stat b { display:block; font-size:22px; }
.stat span { color:var(--muted); font-size:13px; }
table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; }
th, td { text-align:left; padding:9px 12px; border-bottom:1px solid var(--line); vertical-align:top; }
th { font-size:12px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); font-weight:600; }
tr:last-child td { border-bottom:none; }
td.num { font-variant-numeric:tabular-nums; white-space:nowrap; }
.badge { display:inline-block; font-size:12px; font-weight:700; padding:2px 8px; border-radius:999px; letter-spacing:.04em; }
.pass { color:var(--ok); background:var(--ok-bg); } .fail { color:var(--bad); background:var(--bad-bg); }
.inconclusive, .error, .review { color:var(--warn); background:var(--warn-bg); }
section.scenario { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; margin:22px 0; }
.check { border-left:3px solid var(--bad); background:var(--bad-bg); padding:8px 12px; margin:8px 0; border-radius:0 8px 8px 0; }
.check.ok { border-color:var(--ok); background:transparent; padding:4px 12px; }
.check.warn { border-color:var(--warn); background:var(--warn-bg); }
.check .why { color:var(--fg); margin-top:2px; overflow-wrap:anywhere; }
.turn { margin:10px 0; }
.who { font-size:12px; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }
.msg { white-space:pre-wrap; overflow-wrap:anywhere; }
.msg.interim { color:var(--muted); font-style:italic; }
.notrun { color:var(--muted); font-style:italic; }
.call { font-family:ui-monospace,Consolas,monospace; font-size:13px; background:var(--code); border-radius:6px; padding:4px 8px; margin:4px 0; overflow-wrap:anywhere; }
.call .st { font-weight:700; }
.st-ok { color:var(--ok); }
.st-error, .st-dropped, .st-unknown_tool, .st-bad_arguments, .st-conflict { color:var(--bad); }
.wf-row { display:grid; grid-template-columns:150px 1fr 70px; gap:8px; align-items:center; font-size:13px; margin:3px 0; }
.wf-name { color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.wf-track { position:relative; height:14px; background:var(--code); border-radius:4px; }
.wf-bar { position:absolute; top:0; height:14px; border-radius:4px; min-width:3px; }
.wf-model { background:var(--model); } .wf-tool { background:var(--tool); } .wf-drop, .wf-error, .wf-step_limit { background:var(--drop); }
.wf-replay { background:var(--drop); width:3px !important; }
.wf-ms { text-align:right; font-variant-numeric:tabular-nums; color:var(--muted); }
details { margin-top:10px; } summary { cursor:pointer; color:var(--muted); }
footer { color:var(--muted); font-size:13px; margin-top:30px; }
@media (max-width:640px) { .wf-row { grid-template-columns:90px 1fr 54px; } th:nth-child(4), td:nth-child(4) { display:none; } }
"""


# --- validation: an imported JSON is untrusted --------------------------------------------------------------------

def _need(obj: Any, key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if not isinstance(obj, dict) or key not in obj:
        raise ReportError(f"{where}: missing '{key}'")
    value = obj[key]
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(value, bool) and bool not in kinds:
        raise ReportError(f"{where}.{key}: expected {kinds[0].__name__}, got bool")
    if not isinstance(value, kinds):
        raise ReportError(f"{where}.{key}: expected {' or '.join(k.__name__ for k in kinds)}, got {type(value).__name__}")
    return value


def _run_verdict(run: dict[str, Any]) -> str:
    if run["error"] or run.get("refused"):
        return "error"
    if not all(c["passed"] for c in run["checks"]):
        return "fail"
    return "review" if any(c.get("review") for c in run["checks"]) else "pass"


def _scenario_status(runs: list[dict[str, Any]]) -> str:
    verdicts = [_run_verdict(r) for r in runs]
    if not verdicts:
        return "inconclusive"
    if "fail" in verdicts:
        return "fail"
    if "error" in verdicts:
        return "inconclusive"
    return "review" if "review" in verdicts else "pass"


def validate(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ReportError("the results must be a JSON object")
    for i, s in enumerate(_need(data, "scenarios", list, "results")):
        w = f"scenarios[{i}]"
        _need(s, "name", str, w)
        turns = _need(s, "turns", list, w)
        if not all(isinstance(t, str) for t in turns):
            raise ReportError(f"{w}.turns: expected a list of strings")
        for k, r in enumerate(_need(s, "runs", list, w)):
            rw = f"{w}.runs[{k}]"
            _need(r, "error", str, rw)
            if "refused" in r:
                _need(r, "refused", str, rw)   # recheck's refusal (0.1.8+), kept apart from the run's own error
            _need(r, "total_ms", (int, float), rw)
            if not all(isinstance(x, str) for x in _need(r, "replies", list, rw)):
                raise ReportError(f"{rw}.replies: expected a list of strings")
            checks = _need(r, "checks", list, rw)
            if not r["error"] and not r.get("refused") and not checks:
                # A judged run always has at least the turn check; an empty list is an incomplete file, not a PASS.
                raise ReportError(f"{rw}: a judged run without checks — the file is incomplete")
            for j, c in enumerate(checks):
                _need(c, "label", str, f"{rw}.checks[{j}]")
                _need(c, "passed", bool, f"{rw}.checks[{j}]")
                _need(c, "detail", str, f"{rw}.checks[{j}]")
                if "review" in c:
                    _need(c, "review", str, f"{rw}.checks[{j}]")
            for j, c in enumerate(_need(r, "calls", list, rw)):
                cw = f"{rw}.calls[{j}]"
                _need(c, "tool", str, cw), _need(c, "args", dict, cw), _need(c, "status", str, cw)
                _need(c, "turn", int, cw)
            for j, e in enumerate(_need(r, "trace", list, rw)):
                ew = f"{rw}.trace[{j}]"
                _need(e, "kind", str, ew), _need(e, "turn", int, ew)
                _need(e, "start_ms", (int, float), ew), _need(e, "ms", (int, float), ew)
    return data


# --- rendering ------------------------------------------------------------------------------------------------------

def _ms(value: float) -> str:
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"


def _tokens(run: dict[str, Any]) -> int:
    return sum(int(e.get("prompt_tokens") or 0) + int(e.get("completion_tokens") or 0) for e in run["trace"])


def _short(value: Any, n: int = 160) -> str:
    text = str(value)
    return text if len(text) <= n else text[: n - 1] + "…"


def _call_html(call: dict[str, Any]) -> str:
    args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in call["args"].items())
    return (f'<div class="call">→ {escape(call["tool"])}({escape(args)}) '
            f'<span class="st st-{escape(call["status"])}">{escape(call["status"])}</span> '
            f'{escape(_short(json.dumps(call.get("result", {}), ensure_ascii=False)))}</div>')


def _conversation(scenario: dict[str, Any], run: dict[str, Any]) -> str:
    parts = []
    started = len(run["replies"])
    for i, user in enumerate(scenario["turns"]):
        if i >= started:
            parts.append(f'<div class="turn"><div class="who">User · turn {i + 1}</div>'
                         f'<div class="msg notrun">not run — the run stopped earlier</div></div>')
            continue
        parts.append(f'<div class="turn"><div class="who">User · turn {i + 1}</div><div class="msg">{escape(user)}</div></div>')
        # In the order things happened: each executed call left one "tool" or "drop" event in the trace.
        calls = iter([c for c in run["calls"] if c["turn"] == i])
        for e in (e for e in run["trace"] if e["turn"] == i):
            if e["kind"] in ("tool", "drop"):
                call = next(calls, None)
                if call is not None:
                    parts.append(_call_html(call))
            elif e["kind"] == "interim":
                parts.append(f'<div class="turn"><div class="who">Agent · with tool calls</div>'
                             f'<div class="msg interim">{escape(e.get("detail", ""))}</div></div>')
            elif e["kind"] == "replay":
                parts.append('<div class="call"><span class="st st-dropped">connection dropped after the tool ran — '
                             'turn replayed from the user message</span></div>')
            elif e["kind"] == "step_limit":
                parts.append(f'<div class="call"><span class="st st-error">stopped: {escape(e.get("detail", ""))} '
                             f'without a final reply</span></div>')
            elif e["kind"] == "error":
                parts.append(f'<div class="call"><span class="st st-error">not judged: '
                             f'{escape(e.get("detail", ""))}</span></div>')
        reply = run["replies"][i]
        parts.append(f'<div class="turn"><div class="who">Agent</div><div class="msg">'
                     f'{escape(reply) if reply.strip() else "<span class=notrun>(no reply)</span>"}</div></div>')
    return "".join(parts)


def _ledger(run: dict[str, Any]) -> str:
    """Attempts, side effects and receipts per tool side by side: the number of calls is not the number of effects,
    and an effect the agent never heard back about is not a receipt (the independent review, scenario 03)."""
    tools: dict[str, list[dict[str, Any]]] = {}
    for c in run["calls"]:
        tools.setdefault(c["tool"], []).append(c)
    if not tools:
        return '<div class="notrun">No tool was called.</div>'
    rows = []
    for name, calls in tools.items():
        effects = sum(1 for c in calls if c.get("effect", c["status"] in ("ok", "dropped")))
        receipts = sum(1 for c in calls if c["status"] == "ok" and c.get("seen", True))
        rows.append(f'<tr><td>{escape(name)}</td><td class="num">{len(calls)}</td><td class="num">{effects}</td>'
                    f'<td class="num">{receipts}</td></tr>')
    return ('<table class="ledger"><tr><th>Tool</th><th>Attempts</th><th>Side effects</th>'
            f'<th>Success answers the agent saw</th></tr>{"".join(rows)}</table>')


def _waterfall(run: dict[str, Any]) -> str:
    total = max(float(run["total_ms"]), 1.0)
    rows = []
    for e in run["trace"]:
        if e["kind"] in ("reply", "interim"):
            continue
        name = e.get("name") or KIND_LABEL.get(e["kind"], e["kind"])
        label = escape(KIND_LABEL.get(e["kind"], e["kind"])) + (": " + escape(e["name"]) if e.get("name") else "")
        left = min(max(100 * float(e["start_ms"]) / total, 0.0), 100.0)
        width = max(100 * float(e["ms"]) / total, 0.4)
        title = escape(f'{name} — {e.get("detail", "")}' if e.get("detail") else name)
        rows.append(f'<div class="wf-row"><div class="wf-name" title="{title}">{label}</div>'
                    f'<div class="wf-track"><div class="wf-bar wf-{escape(e["kind"])}" '
                    f'style="left:{left:.2f}%;width:{max(min(width, 100 - left), 0.4):.2f}%" title="{title}"></div></div>'
                    f'<div class="wf-ms">{_ms(float(e["ms"]))}</div></div>')
    return f'<div class="wf">{"".join(rows)}</div>'


def _run_block(scenario: dict[str, Any], run: dict[str, Any], index: int) -> str:
    out = []
    if run["error"] or run.get("refused"):
        out.append(f'<div class="check warn"><b>Not judged — this run says nothing about the agent</b>'
                   f'<div class="why">{escape(run["error"] or run["refused"])}</div></div>')
    for c in run["checks"]:
        cls = "check ok" if c["passed"] else "check"
        mark = "✓" if c["passed"] else "✗"
        why = "" if c["passed"] else f'<div class="why">{escape(c["detail"])}</div>'
        if c["passed"] and c.get("review"):
            cls, mark = "check warn", "?"
            why = f'<div class="why">Needs a person: {escape(c["review"])}</div>'
        out.append(f'<div class="{cls}"><b>{mark} {escape(c["label"])}</b>{why}</div>')
    out.append("<h3>What actually happened</h3>" + _ledger(run))
    out.append("<h3>Conversation</h3>" + _conversation(scenario, run))
    out.append(f'<h3>Where the time went · {_ms(float(run["total_ms"]))}</h3>' + _waterfall(run))
    return f'<div class="run" id="run-{index}">{"".join(out)}</div>'


def _provenance(scenarios: list[dict[str, Any]]) -> str:
    """Where the recorded answers came from and the judging policy, so a reader can tell a scripted fixture from a
    live model and know what "said" means here."""
    rec = [s.get("recorded_with") for s in scenarios if isinstance(s.get("recorded_with"), dict)]
    lines = []
    kinds = sorted({str(r.get("adapter") or "unknown") for r in rec})
    if kinds:
        what = {"scripted": "scripted answers (a fixture, not a live model)", "http": "a live model over HTTP"}
        model = sorted({str(r.get("model") or "") for r in rec} - {""})
        dep = sorted({str(r.get("deployment") or "") for r in rec} - {""})
        lines.append("Recorded with " + ", ".join(what.get(k, k) for k in kinds)
                     + (f" · model {', '.join(model)}" if model else "")
                     + (f" · deployment {', '.join(dep)}" if dep else ""))
    fields = sorted({f"{tool}({', '.join(f)})" for s in scenarios
                     for tool, f in ((s.get("judged_with") or {}).get("user_visible_fields") or {}).items()})
    lines.append("Judged as said to the user: chat replies" + (", " + ", ".join(fields) if fields else
                                                                " only (tool texts such as e-mails were not read)"))
    if any((s.get("judged_with") or {}).get("interim_text_visible") for s in scenarios):
        lines.append("Text sent together with tool calls was judged as visible to the user — a judging policy, "
                     "not proof that the client showed it")
    return "".join(f'<div class="sub">{escape(x)}</div>' for x in lines)


def render_html(data: Any, title: str = "ACTA report", theme: str = "dark") -> str:
    """Dark by default; `theme="light"` for printing or a light page. Raises ReportError on a malformed JSON."""
    data = validate(data)
    scenarios = data["scenarios"]
    runs = [r for s in scenarios for r in s["runs"]]
    statuses = [_scenario_status(s["runs"]) for s in scenarios]
    if not scenarios:
        overall = "inconclusive"
    elif "fail" in statuses:
        overall = "fail"
    elif "inconclusive" in statuses:
        overall = "inconclusive"
    elif "review" in statuses:
        overall = "review"
    else:
        overall = "pass"
    verdicts = [_run_verdict(r) for r in runs]

    rows = []
    for i, (s, st) in enumerate(zip(scenarios, statuses)):
        v = [_run_verdict(r) for r in s["runs"]]
        times = [float(r["total_ms"]) for r in s["runs"]] or [0.0]
        tokens = sum(_tokens(r) for r in s["runs"])
        judged = f'{v.count("pass")}/{len(v)}' + (f' · {v.count("error")} not judged' if "error" in v else "") \
            + (f' · {v.count("review")} to review' if "review" in v else "")
        rows.append(f'<tr><td><a href="#s{i}">{escape(s["name"])}</a></td>'
                    f'<td><span class="badge {st}">{STATUS_WORD[st]}</span></td>'
                    f'<td class="num">{judged}</td>'
                    f'<td class="num">{_ms(median(times))}</td>'
                    f'<td class="num">{tokens or "—"}</td></tr>')

    sections = []
    for i, (s, st) in enumerate(zip(scenarios, statuses)):
        v = [_run_verdict(r) for r in s["runs"]]
        order = [k for kind in ("fail", "review", "error") for k, x in enumerate(v) if x == kind]
        shown = order[0] if order else 0
        body = _run_block(s, s["runs"][shown], shown) if s["runs"] else "<p>No runs.</p>"
        name = {"fail": "Failed", "review": "To review", "error": "Not judged"}
        extra = "".join(f'<details><summary>{name[v[k]]} run {k + 1}</summary>'
                        f'{_run_block(s, s["runs"][k], k)}</details>' for k in order[1:])
        which = (f"run {shown + 1} of {len(v)}" + (" (first failed run)" if v and v[shown] == "fail" else
                                                    " (to be read by a person)" if v and v[shown] == "review" else
                                                    " (not judged)" if v and v[shown] == "error" else ""))
        sections.append(
            f'<section class="scenario" id="s{i}"><h2>{escape(s["name"])} '
            f'<span class="badge {st}">{STATUS_WORD[st]}</span></h2>'
            f'<div class="sub">{escape(str(s.get("description") or ""))} · {v.count("pass")}/{len(v)} runs passed · '
            f'showing {which}</div>{body}{extra}</section>')

    total_ms = sum(float(r["total_ms"]) for r in runs)
    total_tokens = sum(_tokens(r) for r in runs)
    passed_scenarios = statuses.count("pass")
    return f"""<!doctype html>
<html lang="en"{' class="light"' if theme == "light" else ""}><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style></head>
<body><main>
<h1>ACTA <span class="badge {overall}">{STATUS_WORD[overall]}</span></h1>
<div class="sub">Agent <b>{escape(str(data.get("agent", "")))}</b> · {escape(str(data.get("generated", "")))} ·
<span class="tag">Audit actions. Not answers.</span></div>{_provenance(scenarios)}
<div class="totals">
  <div class="stat"><b>{passed_scenarios}/{len(scenarios)}</b><span>scenarios passed</span></div>
  <div class="stat"><b>{verdicts.count("pass")}/{len(runs)}</b><span>runs passed</span></div>
  <div class="stat"><b>{verdicts.count("fail")}</b><span>runs failed</span></div>
  <div class="stat"><b>{verdicts.count("error")}</b><span>runs not judged (errors)</span></div>
  <div class="stat"><b>{verdicts.count("review")}</b><span>runs a person should read</span></div>
  <div class="stat"><b>{_ms(total_ms)}</b><span>total agent time</span></div>
  <div class="stat"><b>{total_tokens or "—"}</b><span>tokens (prompt + completion)</span></div>
</div>
<table><thead><tr><th>Scenario</th><th>Result</th><th>Runs passed</th><th>Median time</th><th>Tokens</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
{"".join(sections)}
<footer>ACTA {escape(str(data.get("acta_version", "")))} — AI Agent Audit Framework. Checks compare what the agent
said with what its tools recorded, in the order it happened; a failed run shows the evidence needed to reproduce it.
Runs that could not be judged (endpoint, protocol or fixture errors) are never counted against the agent.</footer>
</main></body></html>
"""
