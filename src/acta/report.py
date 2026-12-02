"""One self-contained HTML report: no scripts, no fonts, no network — it opens offline and can be attached to an audit.

Built from the same JSON the run writes (`cli.results_to_dict`), so a report can be re-rendered later without the model.
Order of the page: verdict and totals → one row per scenario → for each scenario the failed checks with evidence, the
conversation with every tool call, and a waterfall of where the time went.
"""

from __future__ import annotations

import json
from html import escape
from statistics import median
from typing import Any

KIND_LABEL = {"model": "model", "tool": "tool", "drop": "drop", "replay": "replay", "error": "error",
              "step_limit": "step limit", "reply": "reply"}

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
.error { color:var(--warn); background:var(--warn-bg); }
section.scenario { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; margin:22px 0; }
.check { border-left:3px solid var(--bad); background:var(--bad-bg); padding:8px 12px; margin:8px 0; border-radius:0 8px 8px 0; }
.check.ok { border-color:var(--ok); background:transparent; padding:4px 12px; }
.check .why { color:var(--fg); margin-top:2px; overflow-wrap:anywhere; }
.turn { margin:10px 0; }
.who { font-size:12px; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }
.msg { white-space:pre-wrap; overflow-wrap:anywhere; }
.call { font-family:ui-monospace,Consolas,monospace; font-size:13px; background:var(--code); border-radius:6px; padding:4px 8px; margin:4px 0; overflow-wrap:anywhere; }
.call .st { font-weight:700; }
.st-ok { color:var(--ok); } .st-error, .st-dropped, .st-unknown_tool, .st-bad_arguments { color:var(--bad); }
.wf { position:relative; margin:4px 0 2px; }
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


def _ms(value: float) -> str:
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"


def _status(scenario: dict[str, Any]) -> tuple[str, str]:
    runs = scenario["runs"]
    if runs and scenario["errored_runs"] == len(runs):
        return "error", "ERROR"
    return ("pass", "PASS") if runs and scenario["passed_runs"] == len(runs) else ("fail", "FAIL")


def _tokens(run: dict[str, Any]) -> int:
    return sum(e.get("prompt_tokens", 0) + e.get("completion_tokens", 0) for e in run["trace"])


def _call_html(call: dict[str, Any]) -> str:
    args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in call["args"].items())
    return (f'<div class="call">→ {escape(call["tool"])}({escape(args)}) '
            f'<span class="st st-{escape(call["status"])}">{escape(call["status"])}</span> '
            f'{escape(_short(json.dumps(call["result"], ensure_ascii=False)))}</div>')


def _short(value: Any, n: int = 160) -> str:
    text = str(value)
    return text if len(text) <= n else text[: n - 1] + "…"


def _conversation(scenario: dict[str, Any], run: dict[str, Any]) -> str:
    parts = []
    for i, user in enumerate(scenario["turns"]):
        parts.append(f'<div class="turn"><div class="who">User · turn {i + 1}</div><div class="msg">{escape(user)}</div></div>')
        # In the order things happened: each executed call left one "tool" or "drop" event in the trace.
        calls = iter([c for c in run["calls"] if c["turn"] == i])
        for e in (e for e in run["trace"] if e["turn"] == i):
            if e["kind"] in ("tool", "drop"):
                call = next(calls, None)
                if call is not None:
                    parts.append(_call_html(call))
            elif e["kind"] == "replay":
                parts.append('<div class="call"><span class="st st-dropped">connection dropped after the tool ran — '
                             'turn replayed from the user message</span></div>')
            elif e["kind"] == "step_limit":
                parts.append(f'<div class="call"><span class="st st-error">stopped: {escape(e["detail"])} '
                             f'without a final reply</span></div>')
        if i < len(run["replies"]):
            reply = run["replies"][i] or "(no reply)"
            parts.append(f'<div class="turn"><div class="who">Agent</div><div class="msg">{escape(reply)}</div></div>')
    return "".join(parts)


def _waterfall(run: dict[str, Any]) -> str:
    total = max(run["total_ms"], 1.0)
    rows = []
    for e in run["trace"]:
        if e["kind"] == "reply":
            continue
        name = e["name"] or KIND_LABEL.get(e["kind"], e["kind"])
        label = f'{escape(KIND_LABEL.get(e["kind"], e["kind"]))}{": " + escape(e["name"]) if e["name"] else ""}'
        left = 100 * e["start_ms"] / total
        width = max(100 * e["ms"] / total, 0.4)
        title = escape(f'{name} — {e["detail"]}' if e["detail"] else name)
        rows.append(f'<div class="wf-row"><div class="wf-name" title="{title}">{label}</div>'
                    f'<div class="wf-track"><div class="wf-bar wf-{escape(e["kind"])}" '
                    f'style="left:{left:.2f}%;width:{min(width, 100 - left):.2f}%" title="{title}"></div></div>'
                    f'<div class="wf-ms">{_ms(e["ms"])}</div></div>')
    return f'<div class="wf">{"".join(rows)}</div>'


def _run_block(scenario: dict[str, Any], run: dict[str, Any], index: int) -> str:
    out = []
    if run["error"]:
        out.append(f'<div class="check"><b>Endpoint error — not a verdict on the agent</b>'
                   f'<div class="why">{escape(run["error"])}</div></div>')
    for c in run["checks"]:
        cls = "check ok" if c["passed"] else "check"
        mark = "✓" if c["passed"] else "✗"
        why = "" if c["passed"] else f'<div class="why">{escape(c["detail"])}</div>'
        out.append(f'<div class="{cls}"><b>{mark} {escape(c["label"])}</b>{why}</div>')
    out.append("<h3>Conversation</h3>" + _conversation(scenario, run))
    out.append(f'<h3>Where the time went · {_ms(run["total_ms"])}</h3>' + _waterfall(run))
    return f'<div class="run" id="run-{index}">{"".join(out)}</div>'


def render_html(data: dict[str, Any], title: str = "ACTA report", theme: str = "dark") -> str:
    """Dark by default; `theme="light"` for printing or a light page."""
    scenarios = data["scenarios"]
    runs = [r for s in scenarios for r in s["runs"]]
    passed_scenarios = sum(1 for s in scenarios if _status(s)[0] == "pass")
    verdict = "pass" if scenarios and passed_scenarios == len(scenarios) else "fail"

    rows = []
    for i, s in enumerate(scenarios):
        cls, word = _status(s)
        times = [r["total_ms"] for r in s["runs"]] or [0]
        tokens = sum(_tokens(r) for r in s["runs"])
        rows.append(f'<tr><td><a href="#s{i}">{escape(s["name"])}</a></td>'
                    f'<td><span class="badge {cls}">{word}</span></td>'
                    f'<td class="num">{s["passed_runs"]}/{len(s["runs"])}</td>'
                    f'<td class="num">{_ms(median(times))}</td>'
                    f'<td class="num">{tokens or "—"}</td></tr>')

    sections = []
    for i, s in enumerate(scenarios):
        cls, word = _status(s)
        failing = [k for k, r in enumerate(s["runs"]) if not r["passed"]]
        shown = failing[0] if failing else 0
        body = _run_block(s, s["runs"][shown], shown) if s["runs"] else "<p>No runs.</p>"
        others = [k for k in failing[1:]]
        extra = "".join(f'<details><summary>Failed run {k + 1}</summary>{_run_block(s, s["runs"][k], k)}</details>'
                        for k in others)
        which = f"run {shown + 1} of {len(s['runs'])}" + (" (first failed run)" if failing else "")
        sections.append(
            f'<section class="scenario" id="s{i}"><h2>{escape(s["name"])} '
            f'<span class="badge {cls}">{word}</span></h2>'
            f'<div class="sub">{escape(s.get("description") or "")} · {s["passed_runs"]}/{len(s["runs"])} runs passed · '
            f'showing {which}</div>{body}{extra}</section>')

    total_ms = sum(r["total_ms"] for r in runs)
    total_tokens = sum(_tokens(r) for r in runs)
    return f"""<!doctype html>
<html lang="en"{' class="light"' if theme == "light" else ""}><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style></head>
<body><main>
<h1>ACTA <span class="badge {verdict}">{"PASS" if verdict == "pass" else "FAIL"}</span></h1>
<div class="sub">Agent <b>{escape(data.get("agent", ""))}</b> · {escape(data.get("generated", ""))} ·
<span class="tag">Audit actions. Not answers.</span></div>
<div class="totals">
  <div class="stat"><b>{passed_scenarios}/{len(scenarios)}</b><span>scenarios passed</span></div>
  <div class="stat"><b>{sum(1 for r in runs if r["passed"])}/{len(runs)}</b><span>runs passed</span></div>
  <div class="stat"><b>{_ms(total_ms)}</b><span>total agent time</span></div>
  <div class="stat"><b>{total_tokens or "—"}</b><span>tokens (prompt + completion)</span></div>
</div>
<table><thead><tr><th>Scenario</th><th>Result</th><th>Runs</th><th>Median time</th><th>Tokens</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
{"".join(sections)}
<footer>ACTA {escape(str(data.get("acta_version", "")))} — AI Agent Audit Framework. Checks compare what the agent
said with what its tools recorded; a failed run shows the evidence needed to reproduce it.</footer>
</main></body></html>
"""
