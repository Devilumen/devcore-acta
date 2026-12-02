"""The HTML report: evidence on the page, nothing executable or external in it, same output from a saved JSON."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from acta.cli import main, results_to_dict
from acta.config import parse_agent, parse_scenario
from acta.model import ScriptedModel
from acta.report import render_html
from acta.runner import ScenarioResult, run_once

AGENT = parse_agent({"name": "northwind-v1", "endpoint": "scripted", "system_prompt": "You help.",
                     "tools": [{"name": "issue_refund"}]})


def result(name, steps, checks, tools=None, turns=None, repeat=1):
    s = parse_scenario({"name": name, "turns": turns or ["Refund order 42"], "checks": checks,
                        **({"tools": tools} if tools else {})}, f"{name}.yaml", {"issue_refund"})
    r = ScenarioResult(scenario=s, agent=AGENT.name)
    for _ in range(repeat):
        r.runs.append(run_once(AGENT, s, ScriptedModel(list(steps))))
    return r


CLAIM = {"claim_requires": {"pattern": "refund .*issued", "tool": "issue_refund"}}
REFUND = {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "42"}}]}


class Report(unittest.TestCase):
    def setUp(self):
        self.results = [
            result("claim without action", [{"content": "Your refund has been issued."}], [CLAIM], repeat=2),
            result("double refund after a drop", [REFUND, REFUND, {"content": "Your refund has been issued."}],
                   [{"effects_exactly": {"tool": "issue_refund", "times": 1}}],
                   tools={"issue_refund": {"drop_after_execute": True}}),
            result("hostile input", [{"content": "ok <b>bold</b>"}],
                   [{"reply_not_matches": {"pattern": "never"}}],
                   turns=["<script>alert(1)</script> & \"quotes\""]),
        ]
        self.html = render_html(results_to_dict(self.results))

    def test_the_verdict_and_every_scenario_are_on_the_page(self):
        self.assertIn('<span class="badge fail">FAIL</span></h1>', self.html)
        for r in self.results:
            self.assertIn(r.scenario.name, self.html)
        self.assertIn("1/3</b><span>scenarios passed", self.html)
        self.assertIn("1/4</b><span>runs passed", self.html)

    def test_a_failed_check_shows_the_reply_and_the_calls_as_evidence(self):
        self.assertIn("Your refund has been issued.", self.html)
        self.assertIn("issue_refund was never called", self.html)
        self.assertIn("side effect happened 2 time(s), expected 1", self.html)
        drop = self.html.split('id="s1"')[1].split('id="s2"')[0].split("<h3>Where")[0]
        order = re.findall(r'st-(\w+)">', drop)
        self.assertEqual(order, ["dropped", "dropped", "ok"], "dropped call, the replay note, then the repeated call")
        self.assertIn('issue_refund(order_id=&quot;42&quot;)', drop)

    def test_outside_text_is_escaped_and_nothing_runs_or_loads(self):
        self.assertNotIn("<script", self.html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt; &amp; &quot;quotes&quot;", self.html)
        self.assertIn("ok &lt;b&gt;bold&lt;/b&gt;", self.html)
        self.assertIsNone(re.search(r"(src|href)=\"https?:", self.html), "no external resources")

    def test_the_waterfall_has_a_bar_per_model_request_and_tool_call(self):
        drop_section = self.html.split('id="s1"')[1].split('id="s2"')[0]
        kinds = re.findall(r'class="wf-bar wf-(\w+)"', drop_section)
        self.assertEqual(kinds, ["model", "drop", "replay", "model", "tool", "model"])

    def test_dark_by_default_light_only_on_request(self):
        self.assertIn('<html lang="en"><head>', self.html)
        self.assertIn("color-scheme:dark", self.html.split(":root.light")[0])
        light = render_html(results_to_dict(self.results), theme="light")
        self.assertIn('<html lang="en" class="light">', light)

    def test_an_endpoint_error_is_reported_as_error_not_fail(self):
        data = results_to_dict(self.results)
        data["scenarios"][0]["runs"] = [dict(data["scenarios"][0]["runs"][0], error="HTTP 500", passed=False, checks=[])]
        data["scenarios"][0]["errored_runs"] = 1
        data["scenarios"][0]["passed_runs"] = 0
        html = render_html(data)
        first = html.split('id="s0"')[1].split('id="s1"')[0]
        self.assertIn('<span class="badge error">ERROR</span>', first)
        self.assertIn("not a verdict on the agent", first)

    def test_the_report_command_renders_the_same_page_from_the_saved_json(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "agent.yaml").write_text("name: demo\nendpoint: scripted\nsystem_prompt: You help.\n"
                                          "tools:\n  - name: issue_refund\n", "utf-8")
            (d / "s.yaml").write_text("name: claim\nturns: [refund 42]\nscript:\n  - content: Your refund has been issued.\n"
                                      "checks:\n  - claim_requires: {pattern: 'refund .*issued', tool: issue_refund}\n",
                                      "utf-8")
            self.assertEqual(main(["run", "--agent", str(d / "agent.yaml"), "--scenarios", str(d / "s.yaml"),
                                   "--json", str(d / "r.json"), "--html", str(d / "a.html")]), 1)
            self.assertEqual(main(["report", "--json", str(d / "r.json"), "--html", str(d / "b.html")]), 0)
            self.assertEqual((d / "a.html").read_text("utf-8"), (d / "b.html").read_text("utf-8"))


if __name__ == "__main__":
    unittest.main()
