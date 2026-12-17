"""Exercise both CLI evaluation commands with deterministic, offline scenarios."""

import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from acta.cli import main


class JUnitCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scenarios = self.root / "scenarios"
        self.scenarios.mkdir()
        self.agent = Path(__file__).resolve().parents[1] / "examples/smoke/agent.yaml"
        self.saved = self.root / "runs.json"
        self.xml = self.root / "results.xml"

    def scenario(self, name, reply, checks):
        data = {"name": name, "turns": ["Check order A-1."], "checks": checks}
        if reply is not None:
            data["script"] = [{"content": reply}]
        (self.scenarios / f"{len(list(self.scenarios.iterdir()))}.yaml").write_text(json.dumps(data))

    def invoke(self, command, code, counts, *extra):
        args = ["--json", str(self.saved)] if command == "run" else ["--from-json", str(self.saved)]
        actual = main([command, "--agent", str(self.agent), "--scenarios", str(self.scenarios),
                       "--junit", str(self.xml), *args, *extra])
        self.assertEqual(actual, code)
        suite = ET.parse(self.xml).getroot()
        self.assertEqual(tuple(int(suite.attrib[k]) for k in ("tests", "failures", "errors", "skipped")), counts)
        self.assertEqual(len(suite.findall("testcase")), counts[0])
        return suite

    def test_pass_repeated_runs(self):
        self.scenario("Order <ready> & packed", "shipped", [{"reply_matches": {"pattern": "shipped"}}])
        for command in ("run", "recheck"):
            args = ["--repeat", "2"] if command == "run" else []
            suite = self.invoke(command, 0, (2, 0, 0, 0), *args)
            cases = suite.findall("testcase")
            self.assertEqual({c.get("classname") for c in cases}, {"Order <ready> & packed"})
            self.assertEqual(len({c.get("name") for c in cases}), 2)
            self.assertTrue(all(len(c) == 0 for c in cases))

    def test_failed_check_and_broken_fixture(self):
        checks = [{"reply_matches": {"pattern": "shipped", "label": "Status <shipped> & confirmed\x01"}}]
        self.scenario("Wrong status", "pending", checks)
        self.scenario("Broken fixture", None, checks)
        for command in ("run", "recheck"):
            suite = self.invoke(command, 1, (2, 1, 1, 0))
            self.assertIn("Status <shipped> & confirmed\ufffd", suite.findtext("testcase/failure"))
            self.assertIn("no script", suite.findtext("testcase/error"))

    def test_error_only(self):
        self.scenario("Unavailable fixture", None, [{"reply_matches": {"pattern": "shipped"}}])
        for command in ("run", "recheck"):
            self.invoke(command, 2, (1, 0, 1, 0))

    def test_review_only_keeps_statement(self):
        self.scenario("Review", "Your refund was not processed. It has now been approved.",
                      [{"claim_requires": {"tool": "lookup_order", "pattern": "refund.*processed", "topic": "refund"}}])
        for command in ("run", "recheck"):
            suite = self.invoke(command, 2, (1, 0, 0, 1))
            self.assertIn("It has now been approved", suite.findtext("testcase/skipped"))

    def test_no_recorded_runs(self):
        self.scenario("Empty recording", "OK", [{"reply_matches": {"pattern": "OK"}}])
        self.invoke("run", 0, (1, 0, 0, 0))
        saved = json.loads(self.saved.read_text())
        saved["scenarios"][0]["runs"] = []
        self.saved.write_text(json.dumps(saved))
        suite = self.invoke("recheck", 2, (1, 0, 1, 0))
        self.assertIn("No runs", suite.findtext("testcase/error"))

    def test_invalid_config_replaces_an_old_green_report(self):
        self.scenario("Good", "OK", [{"reply_matches": {"pattern": "OK"}}])
        self.invoke("run", 0, (1, 0, 0, 0))
        self.agent = self.root / "absent.yaml"
        for command in ("run", "recheck"):
            suite = self.invoke(command, 2, (1, 0, 1, 0))
            self.assertIn("config error", suite.findtext("testcase/error"))
