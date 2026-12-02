"""Command line: `acta run --agent agent.yaml --scenarios dir/ [--repeat N] [--json out.json]`.

Exit code: 0 when every run of every scenario passed, 1 when a check failed, 2 on a config error or when the model
endpoint failed (that is not a verdict on the agent).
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
from .report import render_html
from .runner import ScenarioResult, recheck, run_scenario


def results_to_dict(results: list[ScenarioResult]) -> dict:
    return {
        "acta_version": __version__,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "agent": results[0].agent if results else "",
        "scenarios": [
            {
                "name": r.scenario.name,
                "description": r.scenario.description,
                "source": r.scenario.source,
                "turns": r.scenario.turns,
                "passed_runs": r.passed_runs,
                "errored_runs": r.errored_runs,
                "runs": [
                    {
                        "passed": run.passed,
                        "error": run.error,
                        "total_ms": round(run.total_ms, 1),
                        "replies": run.replies,
                        "checks": [asdict(c) for c in run.checks],
                        "calls": [asdict(c) for c in run.ledger.calls],
                        "trace": [asdict(e) for e in run.trace],
                    }
                    for run in r.runs
                ],
            }
            for r in results
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="acta", description="ACTA — audit AI agents by their actions.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run scenarios against an agent")
    run.add_argument("--agent", required=True, help="agent config (YAML)")
    run.add_argument("--scenarios", required=True, help="a scenario file or a directory of them")
    run.add_argument("--repeat", type=int, default=1, help="runs per scenario (models are not deterministic)")
    run.add_argument("--json", help="write the full results as JSON")
    run.add_argument("--html", help="write a self-contained HTML report")
    run.add_argument("--theme", choices=["dark", "light"], default="dark", help="report theme (default: dark)")
    rc = sub.add_parser("recheck", help="evaluate the checks again on saved runs, without the model")
    rc.add_argument("--agent", required=True, help="agent config (YAML), for tool names")
    rc.add_argument("--scenarios", required=True, help="the (possibly edited) scenarios")
    rc.add_argument("--from-json", required=True, help="results written by `acta run --json`")
    rc.add_argument("--json", help="write the re-graded results as JSON")
    rc.add_argument("--html", help="write a self-contained HTML report")
    rc.add_argument("--theme", choices=["dark", "light"], default="dark", help="report theme (default: dark)")
    rep = sub.add_parser("report", help="render the HTML report from a results JSON")
    rep.add_argument("--json", required=True, help="results written by `acta run --json`")
    rep.add_argument("--html", required=True, help="where to write the report")
    rep.add_argument("--theme", choices=["dark", "light"], default="dark", help="report theme (default: dark)")
    args = parser.parse_args(argv)

    if args.command == "report":
        try:
            data = json.loads(Path(args.json).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            print(f"cannot read {args.json}: {e}", file=sys.stderr)
            return 2
        Path(args.html).write_text(render_html(data, theme=args.theme), encoding="utf-8")
        print(f"report: {args.html}")
        return 0

    try:
        agent = load_agent(args.agent)
        scenarios = load_scenarios(args.scenarios, agent)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2

    saved: dict[str, list[dict]] = {}
    if args.command == "recheck":
        try:
            old = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            print(f"cannot read {args.from_json}: {e}", file=sys.stderr)
            return 2
        saved = {s["name"]: s["runs"] for s in old["scenarios"]}
        missing = [s.name for s in scenarios if s.name not in saved]
        if missing:
            print(f"no saved runs for: {', '.join(missing)}", file=sys.stderr)
            return 2

    results = []
    for scenario in scenarios:
        if args.command == "recheck":
            r = recheck(scenario, agent.name, saved[scenario.name])
        else:
            r = run_scenario(agent, scenario, repeat=max(1, args.repeat))
        results.append(r)
        mark = "PASS" if r.passed else ("ERROR" if r.errored_runs == len(r.runs) else "FAIL")
        print(f"{mark:5} {scenario.name}  {r.passed_runs}/{len(r.runs)} runs passed")
        for run_i, run_result in enumerate(r.runs):
            if run_result.error:
                print(f"      run {run_i + 1}: endpoint error: {run_result.error}")
            for c in run_result.checks:
                if not c.passed:
                    print(f"      run {run_i + 1}: {c.label}\n        {c.detail}")

    data = results_to_dict(results)
    if args.json:
        Path(args.json).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.html:
        Path(args.html).write_text(render_html(data, theme=args.theme), encoding="utf-8")
        print(f"report: {args.html}")
    if any(r.errored_runs for r in results):
        return 2
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
