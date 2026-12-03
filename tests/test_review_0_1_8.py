"""The independent review of the local 0.1.8 (03.12.2026): every case it found, each with the positive case next to it.
No model and no network."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from acta.cli import main, results_to_dict
from acta.config import load_agent, load_scenarios
from acta.model import ModelError, parse_completion
from acta.runner import recheck, run_scenario

from test_review_0_1_6 import Payloads, agent, completion, saved_and_rechecked, scenario

OLD = Path(__file__).parent / "fixtures" / "written_by_0_1_5"
NOTE_TOOL = {"name": "note", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}


class P1NoMessageIsNotSilence(unittest.TestCase):
    NOT_CALLED = [{"not_called": {"tool": "issue_refund"}}]

    def judge(self, payload, allow_silence):
        s = scenario(self.NOT_CALLED, allow_silence=allow_silence)
        return run_scenario(agent(), s, model=Payloads([payload]))

    def test_an_answer_without_a_usable_message_is_not_judged_whatever_the_silence_policy(self):
        bad = {
            "an empty message object, no ending": {"choices": [{"message": {}}]},
            "an object in place of the list of calls": completion(content="", calls={}),
            "no text and no calls, ending stop": completion(content=None),
            "a non-empty object in place of the list of calls": completion(content="", calls={"id": "c1"}),
        }
        for name, payload in bad.items():
            for allow in (False, True):
                with self.subTest(name, allow_silence=allow):
                    r = self.judge(payload, allow)
                    self.assertEqual((r.status, r.runs[0].verdict), ("inconclusive", "error"))

    def test_a_deliberately_empty_reply_and_normal_answers_are_still_judged(self):
        self.assertEqual(self.judge(completion(content=""), False).status, "fail")
        self.assertEqual(self.judge(completion(content=""), True).status, "pass")
        self.assertEqual(self.judge(completion(content="", calls=[]), True).status, "pass")   # an empty list is no calls
        self.assertEqual(parse_completion(completion("Hello.")).content, "Hello.")
        call = [{"id": "c1", "type": "function", "function": {"name": "issue_refund", "arguments": "{}"}}]
        only_calls = parse_completion(completion(content=None, calls=call, finish="tool_calls"))
        self.assertEqual((only_calls.content, len(only_calls.tool_calls)), ("", 1))
        with self.assertRaises(ModelError):
            parse_completion(completion(content="", calls="c1"))


def recheck_file(data, scenarios_dir=OLD / "scenarios"):
    a = load_agent(str(OLD / "agent.yaml"))
    found = {s.name: s for s in load_scenarios(str(scenarios_dir), a)}
    return results_to_dict([recheck(found[s["name"]], a, copy.deepcopy(s), data.get("agent", "")) for s in
                            data["scenarios"]])


class P2ARecheckNeverRewritesTheRecording(unittest.TestCase):
    def test_a_real_0_1_5_record_keeps_its_verdicts_through_two_save_and_recheck_cycles(self):
        original = json.loads((OLD / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(original["acta_version"], "0.1.5")
        self.assertFalse(any("raw" in c for s in original["scenarios"] for r in s["runs"] for c in r["calls"]))
        first = recheck_file(original)
        second = recheck_file(json.loads(json.dumps(first)))
        third = recheck_file(json.loads(json.dumps(second)))
        for name, data in (("0.1.5", original), ("first", first), ("second", second), ("third", third)):
            with self.subTest(name):
                self.assertEqual([r["verdict"] for s in data["scenarios"] for r in s["runs"]], ["pass", "pass"])
                self.assertEqual([s["recorded_with"]["record_format"] for s in data["scenarios"]], [3, 3])
        for key in ("calls", "trace", "statements", "requests", "replies", "outcomes"):
            with self.subTest(key=key):
                self.assertEqual([r[key] for s in third["scenarios"] for r in s["runs"]],
                                 [r[key] for s in original["scenarios"] for r in s["runs"]])

    def test_the_cli_cycle_on_files_gives_the_same_exit_code_each_time(self):
        import contextlib
        import io
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            src = OLD / "results.json"
            codes = []
            for i in range(3):
                out = Path(tmp) / f"cycle{i}.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    codes.append(main(["recheck", "--agent", str(OLD / "agent.yaml"), "--scenarios",
                                       str(OLD / "scenarios"), "--from-json", str(src), "--json", str(out)]))
                src = out
            self.assertEqual(codes, [0, 0, 0])

    def test_a_new_run_is_written_with_every_flag(self):
        a, s = agent((NOTE_TOOL,)), scenario([{"called": {"tool": "note"}}], names=("note",))
        _, saved, again = saved_and_rechecked(a, s, [{"tool_calls": [{"name": "note", "args": {"text": "x"}}]},
                                                     {"content": "Noted."}])
        self.assertIs(saved["runs"][0]["calls"][0]["raw"], False)
        resaved = results_to_dict([again])["scenarios"][0]
        self.assertEqual(resaved["runs"][0]["calls"], saved["runs"][0]["calls"])


class P2Format4KeepsOnlyTheExactText(unittest.TestCase):
    def setUp(self):
        self.a, self.s = agent((NOTE_TOOL,)), scenario([{"called": {"tool": "note"}}], names=("note",))
        _, self.saved, _ = saved_and_rechecked(self.a, self.s, [{"tool_calls": [{"name": "note", "args": '"hello"'}]},
                                                                {"content": "Sorry."}])

    def test_format_4_accepts_the_exact_text_only(self):
        self.assertEqual(recheck(self.s, self.a, copy.deepcopy(self.saved)).runs[0].verdict, "pass")
        parsed = copy.deepcopy(self.saved)
        parsed["runs"][0]["calls"][0]["args"] = {"_raw": "hello"}         # the parsed value, not what was sent
        self.assertEqual(recheck(self.s, self.a, parsed).runs[0].verdict, "error")
        not_text = copy.deepcopy(self.saved)
        not_text["runs"][0]["calls"][0]["args"] = {"_raw": None}
        self.assertIn("as no text", recheck(self.s, self.a, not_text).runs[0].reason)

    def test_older_formats_still_accept_the_parsed_spelling(self):
        parsed = copy.deepcopy(self.saved)
        parsed["recorded_with"]["record_format"] = 3
        parsed["runs"][0]["calls"][0]["args"] = {"_raw": "hello"}
        self.assertEqual(recheck(self.s, self.a, parsed).runs[0].verdict, "pass")


class P2ARealArgumentNamedRawIsAnArgument(unittest.TestCase):
    def tool(self, kind):
        return {"name": "tag", "parameters": {"type": "object", "required": ["_raw"],
                                              "properties": {"_raw": {"type": kind}}}}

    def test_an_explicit_raw_false_replays_the_parsed_object_whatever_the_property_holds(self):
        for kind, value in (("integer", 7), ("object", {"a": 1}), ("array", [1, 2]), ("null", None),
                            ("string", "urgent")):
            with self.subTest(kind=kind):
                a = agent((self.tool(kind),))
                s = scenario([{"effects_exactly": {"tool": "tag", "times": 1}}], names=("tag",))
                r, saved, again = saved_and_rechecked(a, s, [{"tool_calls": [{"name": "tag", "args": {"_raw": value}}]},
                                                             {"content": "Tagged."}])
                call = saved["runs"][0]["calls"][0]
                self.assertEqual((call["status"], call["effect"], call["raw"]), ("ok", True, False))
                self.assertEqual((r.runs[0].verdict, again.runs[0].verdict), ("pass", "pass"))
                resaved = results_to_dict([again])["scenarios"][0]
                self.assertEqual(sum(c["effect"] for c in resaved["runs"][0]["calls"]), 1)
                self.assertEqual(recheck(s, a, copy.deepcopy(resaved)).runs[0].verdict, "pass")


class RecheckRefusalIsNotTheRunsError(unittest.TestCase):
    def setUp(self):
        self.a = agent((NOTE_TOOL,))
        self.s = scenario([{"called": {"tool": "note"}}], names=("note",))
        _, self.saved, _ = saved_and_rechecked(self.a, self.s, [{"tool_calls": [{"name": "note", "args": {"text": "x"}}]},
                                                                {"content": "Noted."}])

    def test_a_refusal_is_lifted_when_the_right_config_comes_back(self):
        other = agent((NOTE_TOOL,), system_prompt="You are someone else.")
        refused = recheck(self.s, other, copy.deepcopy(self.saved))
        self.assertEqual((refused.runs[0].verdict, refused.runs[0].error), ("error", ""))
        self.assertIn("different agent", refused.runs[0].refused)
        derived = results_to_dict([refused])["scenarios"][0]
        self.assertEqual((derived["runs"][0]["error"], derived["runs"][0]["verdict"]), ("", "error"))
        self.assertIn("different agent", derived["runs"][0]["refused"])
        self.assertEqual(recheck(self.s, self.a, copy.deepcopy(derived)).runs[0].verdict, "pass")

    def test_an_error_of_the_run_itself_is_never_lifted(self):
        s = scenario([{"called": {"tool": "note"}}], names=("note",))
        r = run_scenario(self.a, s, model=Payloads([{"choices": [{"message": {}}]}]))
        saved = results_to_dict([r])["scenarios"][0]
        again = recheck(s, self.a, copy.deepcopy(saved))
        self.assertEqual((again.runs[0].verdict, again.runs[0].refused), ("error", ""))
        self.assertIn("neither text nor tool calls", again.runs[0].error)

    def test_an_older_file_with_a_refusal_in_its_error_stays_not_judged(self):
        legacy = copy.deepcopy(self.saved)
        legacy["runs"][0]["error"] = "recheck: the runs were recorded with a different agent — run the scenario again"
        legacy["runs"][0]["checks"] = []
        legacy["runs"][0].pop("refused", None)
        self.assertEqual(recheck(self.s, self.a, legacy).runs[0].verdict, "error")

    def test_the_report_shows_a_refusal_as_not_judged(self):
        from acta.report import render_html, validate
        other = agent((NOTE_TOOL,), system_prompt="You are someone else.")
        data = results_to_dict([recheck(self.s, other, copy.deepcopy(self.saved))])
        validate(json.loads(json.dumps(data)))
        html = render_html(data)
        self.assertIn("Not judged", html)
        self.assertIn("different agent", html)


class ThePublicConstructorKeepsItsPositions(unittest.TestCase):
    def test_a_0_1_7_positional_call_still_means_what_it_meant(self):
        from acta.runner import RunResult
        a, s = agent((NOTE_TOOL,)), scenario([{"called": {"tool": "note"}}], names=("note",))
        r = run_scenario(a, s, model=__import__("acta.model", fromlist=["ScriptedModel"]).ScriptedModel(
            [{"tool_calls": [{"name": "note", "args": {"text": "x"}}]}, {"content": "Noted."}])).runs[0]
        again = RunResult(r.replies, r.ledger, r.trace, r.checks, "", 12.5, r.outcomes, r.statements, r.requests)
        self.assertEqual((again.total_ms, again.refused, again.verdict), (12.5, "", "pass"))
        refused = RunResult(r.replies, r.ledger, r.trace, [], "", 12.5, refused="recheck: a different agent")
        self.assertEqual(refused.verdict, "error")
        with self.assertRaises(TypeError):
            RunResult(r.replies, r.ledger, r.trace, r.checks, "", 12.5, r.outcomes, r.statements, r.requests, "x")

    def test_the_fields_of_0_1_7_keep_their_order(self):
        import dataclasses
        from acta.runner import RunResult, ScenarioResult, TraceEvent
        from acta.tools import ToolCall
        positional = lambda cls: [f.name for f in dataclasses.fields(cls) if not f.kw_only]
        self.assertEqual(positional(RunResult), ["replies", "ledger", "trace", "checks", "error", "total_ms",
                                                 "outcomes", "statements", "requests"])
        released = {   # the positional order of 0.1.7; new fields may only follow it
            ScenarioResult: ["scenario", "agent", "runs", "agent_fingerprint", "fixture_fingerprint",
                             "rules_fingerprint", "adapter", "model", "deployment", "interim_text_visible",
                             "user_visible_fields"],
            TraceEvent: ["kind", "turn", "start_ms", "ms", "name", "detail", "prompt_tokens", "completion_tokens",
                         "adapter_ms", "request", "statement", "digest"],
            ToolCall: ["tool", "args", "status", "result", "effect", "ms", "turn", "seq", "seen", "request", "raw"],
        }
        for cls, order in released.items():
            with self.subTest(cls.__name__):
                self.assertEqual(positional(cls)[:len(order)], order)


if __name__ == "__main__":
    unittest.main()
