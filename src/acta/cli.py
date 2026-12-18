"""Command line.

    acta run      --agent agent.yaml --scenarios dir/ [--repeat N] [--json out.json] [--html out.html] [--junit results.xml]
    acta recheck  --agent agent.yaml --scenarios dir/ --from-json old.json [--json new.json] [--html out.html] [--junit results.xml]
    acta report   --json results.json --html out.html

Verdicts per scenario: PASS (every run passed), FAIL (a check failed in some run), INCONCLUSIVE (no failure, but some
runs could not be judged: endpoint, protocol or fixture errors — never counted against the agent).
Exit code: 1 when any scenario FAILs, else 2 when any is INCONCLUSIVE or a config is invalid, else 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import ConfigError, load_agent, load_scenarios
from .junit import render_junit
from .report import ReportError, render_html, validate
from .runner import RECORD_FORMAT, RunResult, ScenarioResult, recheck, run_scenario

RESULTS_FORMAT = RECORD_FORMAT   # the format this version writes; a re-judged file keeps its recording's own format


_EVIDENCE = ("total_ms", "replies", "outcomes", "statements", "calls", "trace", "requests")


def _run_to_dict(run: RunResult) -> dict:
    """A run as JSON. A re-judged run keeps the evidence of its recording exactly as it was read (the independent
    review of 0.1.8): only the verdict, the checks and a recheck's refusal are new."""
    out = {"verdict": run.verdict, "error": run.error, "refused": run.refused}
    if run.record is not None and all(k in run.record for k in _EVIDENCE):
        out.update({k: run.record[k] for k in _EVIDENCE})
        out["checks"] = [asdict(c) for c in run.checks]
        return {k: out[k] for k in ("verdict", "error", "refused", "total_ms", "replies", "outcomes", "statements", "checks",
                                    "calls", "trace", "requests")}
    return {"verdict": run.verdict, "error": run.error, "refused": run.refused, "total_ms": round(run.total_ms, 1), "replies": run.replies,
            "outcomes": run.outcomes, "statements": [asdict(s) for s in run.statements],
            "checks": [asdict(c) for c in run.checks], "calls": [asdict(c) for c in run.ledger.calls],
            "trace": [asdict(e) for e in run.trace], "requests": [asdict(q) for q in run.requests]}


def results_to_dict(results: list[ScenarioResult]) -> dict:
    return {
        "format": RESULTS_FORMAT,
        "acta_version": __version__,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "agent": results[0].agent if results else "",
        "scenarios": [
            {
                "name": r.scenario.name,
                "description": r.scenario.description,
                "source": r.scenario.source,
                "turns": r.scenario.turns,
                "agent_fingerprint": r.agent_fingerprint,
                "fixture_fingerprint": r.fixture_fingerprint,
                "rules_fingerprint": r.rules_fingerprint,
                "recorded_with": {"agent": r.agent, "adapter": r.adapter, "model": r.model,
                                  "deployment": r.deployment, "record_format": r.record_format},
                "unconfirmed": r.unconfirmed,
                "judged_with": {"interim_text_visible": r.interim_text_visible,
                                "user_visible_fields": r.user_visible_fields},
                "status": r.status,
                "runs": [_run_to_dict(run) for run in r.runs],
            }
            for r in results
        ],
    }


def _print(results: list[ScenarioResult]) -> None:
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL", "inconclusive": "INCONCLUSIVE", "review": "NEEDS REVIEW"}[r.status]
        extra = (f", {r.errored_runs} not judged (errors)" if r.errored_runs else "") + \
                (f", {r.review_runs} to be read by a person" if r.review_runs else "")
        print(f"{mark:12} {r.scenario.name}  {r.passed_runs}/{len(r.runs)} runs passed{extra}")
        for i, run in enumerate(r.runs):
            if run.reason:
                print(f"             run {i + 1}: not judged: {run.reason}")
            for c in run.checks:
                if not c.passed:
                    print(f"             run {i + 1}: {c.label}\n               {c.detail}")
                elif c.review:
                    print(f"             run {i + 1}: needs review: {c.label}\n               {c.review}")


def _print_unconfirmed(results: list[ScenarioResult]) -> None:
    for note in dict.fromkeys(n for r in results for n in r.unconfirmed):
        print(f"not confirmed by these records: {note}")


def _exit_code(results: list[ScenarioResult]) -> int:
    if any(r.status == "fail" for r in results):
        return 1
    return 2 if any(r.status in ("inconclusive", "review") for r in results) else 0


def _write_junit(path: str, results: list[ScenarioResult], input_error: str = "") -> bool:
    try:
        Path(path).write_text(render_junit(results, input_error), encoding="utf-8")
    except OSError as e:
        print(f"cannot write {path}: {e}", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="acta", description="ACTA — audit AI agents by their actions.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run scenarios against an agent")
    run.add_argument("--agent", required=True, help="agent config (YAML)")
    run.add_argument("--scenarios", required=True, help="a scenario file or a directory of them")
    run.add_argument("--repeat", type=int, default=1, help="runs per scenario (models are not deterministic)")
    rc = sub.add_parser("recheck", help="evaluate the checks again on saved runs, without the model")
    rc.add_argument("--agent", required=True, help="agent config (YAML)")
    rc.add_argument("--scenarios", required=True, help="the (possibly edited) scenarios")
    rc.add_argument("--from-json", required=True, help="results written by `acta run --json`")
    for p in (run, rc):
        p.add_argument("--json", help="write the full results as JSON")
        p.add_argument("--html", help="write a self-contained HTML report")
        p.add_argument("--junit", help="write per-run JUnit XML for CI")
        p.add_argument("--theme", choices=["dark", "light"], default="dark", help="report theme (default: dark)")
    rep = sub.add_parser("report", help="render the HTML report from a results JSON")
    rep.add_argument("--json", required=True, help="results written by `acta run --json`")
    rep.add_argument("--html", required=True, help="where to write the report")
    rep.add_argument("--theme", choices=["dark", "light"], default="dark", help="report theme (default: dark)")
    args = parser.parse_args(argv)

    if args.command == "report":
        try:
            data = json.loads(Path(args.json).read_text(encoding="utf-8"))
            html = render_html(data, theme=args.theme)
        except (OSError, json.JSONDecodeError, ReportError) as e:
            print(f"cannot render {args.json}: {e}", file=sys.stderr)
            return 2
        Path(args.html).write_text(html, encoding="utf-8")
        print(f"report: {args.html}")
        return 0

    def input_error(message: str) -> int:
        print(message, file=sys.stderr)
        if args.junit:
            _write_junit(args.junit, [], message)
        return 2

    try:
        agent = load_agent(args.agent)
        scenarios = load_scenarios(args.scenarios, agent)
    except (ConfigError, OSError, UnicodeError) as e:
        return input_error(f"config error: {e}")

    results = []
    if args.command == "recheck":
        try:
            old = validate(json.loads(Path(args.from_json).read_text(encoding="utf-8")))
            saved = {s["name"]: s for s in old["scenarios"]}
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ReportError) as e:
            return input_error(f"cannot read {args.from_json}: {e}")
        missing = [s.name for s in scenarios if s.name not in saved]
        if missing:
            return input_error(f"no saved runs for: {', '.join(missing)}")
        results = [recheck(s, agent, saved[s.name], str(old.get("agent") or "")) for s in scenarios]
    else:
        results = [run_scenario(agent, s, repeat=max(1, args.repeat)) for s in scenarios]

    _print(results)
    _print_unconfirmed(results)
    data = results_to_dict(results)
    if args.json:
        Path(args.json).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.html:
        Path(args.html).write_text(render_html(data, theme=args.theme), encoding="utf-8")
        print(f"report: {args.html}")
    code = _exit_code(results)
    if args.junit and not _write_junit(args.junit, results):
        return code or 2
    return code


if __name__ == "__main__":
    sys.exit(main())
