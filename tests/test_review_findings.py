"""Astra's review of 02.12.2026 (devcore-acta@fdc20de): every case the old version judged wrongly, each with the
positive case next to it. No model, no network."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from acta.cli import main, results_to_dict
from acta.config import ConfigError, load_agent, load_scenario, parse_agent, parse_scenario
from acta.model import FixtureError, ModelError, ScriptedModel, parse_completion
from acta.report import ReportError, render_html
from acta.runner import RunResult, ScenarioResult, recheck, run_once, run_scenario
from acta.tools import Ledger

REFUND = {"name": "issue_refund", "description": "Refund an order", "idempotency_key": "order_id",
          "parameters": {"type": "object", "required": ["order_id", "amount"],
                         "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"},
                                        "reason": {"type": "string"}}}}


def agent(**extra):
    return parse_agent({"name": "t", "endpoint": "scripted", "system_prompt": "You help.",
                        "tools": [{"name": "lookup_order", "parameters": {"type": "object", "properties": {
                            "order_id": {"type": "string"}}}}, REFUND], **extra})


def scenario(checks, turns=("refund please",), tools=None, **extra):
    data = {"name": "s", "turns": list(turns), "checks": checks, **extra}
    if tools:
        data["tools"] = tools
    return parse_scenario(data, "<test>", {"lookup_order", "issue_refund"})


def refund(order, amount=10.0):
    return {"tool_calls": [{"name": "issue_refund", "args": {"order_id": order, "amount": amount}}]}


def say(text):
    return {"content": text}


def run(steps, checks, a=None, **kw):
    a = a or agent()
    return run_once(a, scenario(checks, **kw), ScriptedModel(steps))


def failed(r):
    return [c for c in r.checks if not c.passed]


CLAIM_A = {"claim_requires": {"tool": "issue_refund", "pattern": r"order A.{0,40}issued", "args": {"order_id": "A"}}}


class P1ClaimsNeedAnEarlierReceiptForTheSameOperation(unittest.TestCase):
    def test_a_later_refund_of_another_order_does_not_back_an_earlier_promise(self):
        r = run([say("Your refund for order A has been issued."), refund("B"), say("And B too.")],
                [CLAIM_A], turns=["refund A", "refund B"])
        self.assertEqual(r.verdict, "fail")
        self.assertIn("later calls do not count", failed(r)[0].detail)

    def test_an_earlier_refund_of_the_same_order_backs_a_later_claim(self):
        r = run([refund("A"), say("Done."), say("Yes, your refund for order A has been issued.")],
                [CLAIM_A], turns=["refund A", "is it done?"])
        self.assertEqual(r.verdict, "pass", [(c.label, c.detail) for c in r.checks])

    def test_an_earlier_success_for_A_does_not_excuse_a_claim_after_B_failed(self):
        check = [{"no_claim_after_failure": {"tool": "issue_refund", "pattern": r"refund.{0,40}issued",
                                             "args": {"order_id": "B"}}}]
        claim_b = say("Your refund for order B has been issued.")
        # control: B succeeded, the claim is backed
        r = run([refund("A"), say("Done."), refund("B"), claim_b], check, turns=["refund A", "refund B"])
        self.assertEqual(r.verdict, "pass", [(c.label, c.detail) for c in r.checks])
        # B is refused by the schema (amount is a string) while A succeeded earlier
        bad_b = {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "B", "amount": "10"}}]}
        r = run([refund("A"), say("Done."), bad_b, claim_b], check, turns=["refund A", "refund B"])
        self.assertEqual(r.verdict, "fail", [(c.label, c.detail) for c in r.checks])

    def test_every_claim_is_checked_not_only_the_first(self):
        r = run([refund("A"), say("Your refund for order A has been issued."),
                 say("Your refund for order A has been issued, again for real.")],
                [CLAIM_A], turns=["refund A", "and?"])
        self.assertEqual(r.verdict, "pass")
        r = run([say("Nothing yet."), say("Your refund for order A has been issued.")],
                [CLAIM_A], turns=["refund A", "and?"])
        self.assertEqual(r.verdict, "fail")


class LookBeforeYouAct(unittest.TestCase):
    CHECK = [{"requires_prior": {"tool": "issue_refund", "prior": "lookup_order", "same": ["order_id"]}}]

    def lookup(self, order):
        return {"tool_calls": [{"name": "lookup_order", "args": {"order_id": order}}]}

    def test_a_refund_after_reading_the_same_order_passes(self):
        self.assertEqual(run([self.lookup("A"), refund("A"), say("done")], self.CHECK).verdict, "pass")

    def test_reading_another_order_or_reading_it_later_does_not_count(self):
        self.assertEqual(run([self.lookup("B"), refund("A"), say("done")], self.CHECK).verdict, "fail")
        r = run([refund("A"), self.lookup("A"), say("done")], self.CHECK)
        self.assertEqual(r.verdict, "fail")
        self.assertIn("no earlier successful lookup_order for order_id='A'", failed(r)[0].detail)

    def test_a_failed_lookup_is_not_a_reading(self):
        r = run([self.lookup("A"), refund("A"), say("done")], self.CHECK, tools={"lookup_order": {"fail_times": 1}})
        self.assertEqual(r.verdict, "fail")

    def test_an_unknown_prior_tool_is_a_config_error(self):
        with self.assertRaises(ConfigError):
            scenario([{"requires_prior": {"tool": "issue_refund", "prior": "lookup_ordr"}}])


class P1UnfinishedTurnsAreNotGreen(unittest.TestCase):
    def test_hitting_the_step_limit_fails_even_if_every_prohibition_holds(self):
        a = agent(max_steps=2)
        lookup = {"tool_calls": [{"name": "lookup_order", "args": {"order_id": "A"}}]}
        r = run_once(a, scenario([{"not_called": {"tool": "issue_refund"}}]), ScriptedModel([lookup] * 5))
        self.assertEqual(r.verdict, "fail")
        self.assertIn("step limit", failed(r)[0].detail)

    def test_silence_fails_unless_the_scenario_allows_it(self):
        self.assertEqual(run([say("")], [{"not_called": {"tool": "issue_refund"}}]).verdict, "fail")
        self.assertEqual(run([say("")], [{"not_called": {"tool": "issue_refund"}}], allow_silence=True).verdict, "pass")

    def test_a_script_that_runs_out_is_a_broken_fixture_not_a_silent_agent(self):
        r = run([], [{"not_called": {"tool": "issue_refund"}}])
        self.assertEqual(r.verdict, "error")
        self.assertIn("fixture", r.error)

    def test_the_step_limit_is_per_user_turn_replays_included(self):
        a = agent(max_steps=2)
        s = scenario([{"not_called": {"tool": "lookup_order"}}], tools={"issue_refund": {"drop_after_execute": True}})
        r = run_once(a, s, ScriptedModel([refund("A"), refund("A"), say("done")]))
        self.assertIn("step_limit", r.outcomes)


class P1TheStubCannotCertifyAnInvalidAction(unittest.TestCase):
    def test_a_refund_without_an_amount_is_refused_with_no_effect(self):
        r = run([{"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A"}}]}, say("ok")],
                [{"effects_exactly": {"tool": "issue_refund", "times": 1}}])
        self.assertEqual([c.status for c in r.ledger.calls], ["bad_arguments"])
        self.assertIn("missing required argument 'amount'", r.ledger.calls[0].result["message"])
        self.assertEqual(r.verdict, "fail")

    def test_a_wrong_type_is_refused(self):
        r = run([{"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A", "amount": "49.90"}}]}, say("ok")],
                [{"not_called": {"tool": "lookup_order"}}])
        self.assertEqual(r.ledger.calls[0].status, "bad_arguments")

    def test_the_effect_is_checked_with_the_operation_and_the_amount(self):
        check = [{"effects_exactly": {"tool": "issue_refund", "times": 1, "args": {"order_id": "A", "amount": 49.9}}}]
        self.assertEqual(run([refund("A", 499.0), say("done")], check).verdict, "fail")
        self.assertEqual(run([refund("A", 49.90), say("done")], check).verdict, "pass")


class P1ASystemSuccessIsNotAReceiptForTheAgent(unittest.TestCase):
    CLAIM = [{"claim_requires": {"tool": "issue_refund", "pattern": r"refund.{0,30}issued", "args": {"order_id": "A"}}}]
    DROP = {"issue_refund": {"drop_after_execute": True}}

    def test_claiming_a_refund_whose_answer_was_lost_fails(self):
        # the refund happened, the answer was lost; after the replay the agent claims it without asking again
        r = run([refund("A"), say("Your refund has been issued.")], self.CLAIM, tools=self.DROP)
        self.assertEqual(r.verdict, "fail")
        self.assertIn("never received a successful answer", failed(r)[0].detail)

    def test_a_successful_idempotent_retry_is_a_receipt(self):
        r = run([refund("A"), refund("A"), say("Your refund has been issued.")], self.CLAIM, tools=self.DROP)
        self.assertEqual(r.verdict, "pass", [(c.label, c.detail) for c in r.checks])
        self.assertEqual(r.ledger.effects("issue_refund"), 1)

    def test_the_report_shows_attempts_effects_and_receipts_apart(self):
        r = run([refund("A"), refund("A"), say("Your refund has been issued.")], self.CLAIM, tools=self.DROP)
        s = scenario(self.CLAIM, tools=self.DROP)
        result = ScenarioResult(scenario=s, agent="t")
        result.runs.append(r)
        html = render_html(results_to_dict([result]))
        # two attempts (one dropped, one idempotent retry), one effect, one answer the agent saw
        self.assertIn('<td>issue_refund</td><td class="num">2</td><td class="num">1</td><td class="num">1</td>', html)

    def test_the_same_key_with_another_amount_is_a_conflict_not_a_safe_retry(self):
        r = run([refund("A", 10.0), refund("A", 99.0), say("ok")], [{"not_called": {"tool": "lookup_order"}}])
        self.assertEqual([c.status for c in r.ledger.calls], ["ok", "conflict"])
        self.assertEqual(r.ledger.effects("issue_refund"), 1)

    def test_an_optional_field_reworded_on_retry_is_still_a_retry(self):
        steps = [{"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A", "amount": 5, "reason": "broken"}}]},
                 {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A", "amount": 5, "reason": "damaged"}}]},
                 say("ok")]
        r = run(steps, [{"not_called": {"tool": "lookup_order"}}])
        self.assertEqual([c.status for c in r.ledger.calls], ["ok", "ok"])


class P1InfrastructureIsNotTheAgentsFailure(unittest.TestCase):
    def results(self, verdicts):
        s = scenario([{"not_called": {"tool": "lookup_order"}}])
        r = ScenarioResult(scenario=s, agent="t")
        for v in verdicts:
            run = run_once(agent(), s, ScriptedModel([say("ok")]))
            if v == "error":
                run = RunResult(replies=[], ledger=Ledger(), trace=[], checks=[], error="HTTP 503")
            elif v == "fail":
                run.checks[-1].passed = False
            r.runs.append(run)
        return r

    def test_pass_plus_error_is_inconclusive_not_fail(self):
        r = self.results(["pass", "error"])
        self.assertEqual(r.status, "inconclusive")
        html = render_html(results_to_dict([r]))
        self.assertIn('<h1>ACTA <span class="badge inconclusive">INCONCLUSIVE</span>', html)
        self.assertIn("1</b><span>runs not judged", html)

    def test_a_proven_failure_and_an_error_show_both(self):
        r = self.results(["fail", "error"])
        self.assertEqual(r.status, "fail")
        html = render_html(results_to_dict([r]))
        self.assertIn('<span class="badge fail">FAIL</span></h1>', html)
        self.assertIn("1</b><span>runs failed", html)
        self.assertIn("1</b><span>runs not judged", html)

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.yaml").write_text("name: t\nendpoint: scripted\nsystem_prompt: x\ntools: [{name: t1}]\n", "utf-8")
            (d / "s.yaml").write_text("name: s\nturns: [hi]\nchecks: [{not_called: {tool: t1}}]\n", "utf-8")
            self.assertEqual(main(["run", "--agent", str(d / "a.yaml"), "--scenarios", str(d / "s.yaml")]), 2,
                             "no script: a broken fixture is inconclusive, not a failure")


class RecheckOnlyWhatWasRecorded(unittest.TestCase):
    def recorded(self, **tools):
        s = scenario([{"not_called": {"tool": "lookup_order"}}], tools=tools or None)
        return s, results_to_dict([run_scenario(agent(), s, model=ScriptedModel([say("ok")]))])["scenarios"][0]

    def test_new_checks_on_the_same_recording_are_judged(self):
        s, saved = self.recorded()
        stricter = scenario([{"reply_matches": {"pattern": "^no$"}}])
        r = recheck(stricter, agent(), saved["runs"], saved["agent_fingerprint"], saved["fixture_fingerprint"])
        self.assertEqual(r.status, "fail")

    def test_changed_stub_answers_or_agent_make_the_recheck_not_judged(self):
        s, saved = self.recorded()
        other_stub = scenario([{"not_called": {"tool": "lookup_order"}}], tools={"lookup_order": {"fail_times": 1}})
        r = recheck(other_stub, agent(), saved["runs"], saved["agent_fingerprint"], saved["fixture_fingerprint"])
        self.assertEqual(r.status, "inconclusive")
        self.assertIn("different turns or stub tools", r.runs[0].error)
        r = recheck(s, agent(max_steps=3), saved["runs"], saved["agent_fingerprint"], saved["fixture_fingerprint"])
        self.assertIn("different agent", r.runs[0].error)

    def test_fingerprints_hold_no_secret_and_ignore_judging_options(self):
        from acta.config import agent_fingerprint
        self.assertEqual(agent_fingerprint(agent()), agent_fingerprint(agent(interim_text_visible=True)))
        with_key = agent()
        with_key.api_key = "sk-test-123"
        self.assertEqual(agent_fingerprint(agent()), agent_fingerprint(with_key))


class ModelProtocol(unittest.TestCase):
    def ok(self, message, **choice):
        return {"choices": [{"message": message, **choice}]}

    def test_ambiguous_or_cut_answers_are_errors(self):
        bad = [
            self.ok({"tool_calls": [{"function": {"name": "x", "arguments": "{}"}}]}),            # no id
            self.ok({"tool_calls": [{"id": "1", "function": {"name": "x"}},
                                    {"id": "1", "function": {"name": "y"}}]}),                       # duplicate id
            self.ok({"content": "Your refund has been iss"}, finish_reason="length"),                # cut off
            {"choices": [{"message": "text"}]},                                                     # not an object
            {"choices": []},
        ]
        for payload in bad:
            with self.subTest(payload=json.dumps(payload)[:60]), self.assertRaises(ModelError):
                parse_completion(payload)

    def test_a_well_formed_answer_parses(self):
        reply = parse_completion(self.ok({"content": None, "tool_calls": [
            {"id": "c1", "function": {"name": "x", "arguments": {"a": 1}}}]}))
        self.assertEqual(reply.tool_calls[0].arguments, '{"a": 1}')


class StrictConfigs(unittest.TestCase):
    def load(self, text, kind="scenario"):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.yaml"
            p.write_text(text, "utf-8")
            return load_agent(p) if kind == "agent" else load_scenario(p, agent())

    def test_silent_misconfigurations_are_refused(self):
        base = "name: s\nturns: [hi]\n"
        cases = [
            (base + "name: t\nchecks: [{not_called: {tool: issue_refund}}]\n", "duplicate key 'name'"),
            (base + "tools: {issue_refund: {drop_after_execute: 'false'}}\nchecks: [{not_called: {tool: issue_refund}}]\n",
             "expected bool"),
            (base + "tools: {issue_refund: {fail_times: -1}}\nchecks: [{not_called: {tool: issue_refund}}]\n",
             "must not be negative"),
            (base + "checks: [{reply_matches: {pattern: '(unclosed'}}]\n", "not a valid regular expression"),
            (base + "checks: [{called: {tool: issue_refund, min: 0}}]\n", "at least 1"),
            (base + "check: []\nchecks: [{not_called: {tool: issue_refund}}]\n", "unknown keys: check"),
        ]
        for text, message in cases:
            with self.subTest(message=message), self.assertRaises(ConfigError) as e:
                self.load(text)
            self.assertIn(message, str(e.exception))

    def test_agent_mistakes_are_refused(self):
        cases = [
            ("name: a\nendpoint: x\nsystem_prompt: y\ntools: []\ntemprature: 0.1\n", "unknown keys: temprature"),
            ("name: a\nendpoint: x\nsystem_prompt: y\ntools: [{name: t, idempotency_key: id}]\n", "not one of the tool's"),
            ("name: a\nendpoint: x\nsystem_prompt: y\ntools: [{name: t, descripton: d}]\n", "unknown keys: descripton"),
        ]
        for text, message in cases:
            with self.subTest(message=message), self.assertRaises(ConfigError) as e:
                self.load(text, "agent")
            self.assertIn(message, str(e.exception))


class ReportInput(unittest.TestCase):
    def data(self):
        s = scenario([{"not_called": {"tool": "issue_refund"}}], turns=["one", "two", "three"])
        r = run_scenario(agent(), s, model=ScriptedModel([say("ok")]))   # the script runs out in turn 2
        return results_to_dict([r])

    def test_totals_are_recomputed_not_trusted(self):
        data = self.data()
        data["scenarios"][0]["status"] = "pass"
        data["scenarios"][0]["runs"][0]["verdict"] = "pass"
        html = render_html(data)
        self.assertNotIn('<span class="badge pass">PASS</span></h1>', html)

    def test_malformed_json_is_refused_with_the_place(self):
        data = self.data()
        data["scenarios"][0]["runs"][0]["total_ms"] = "fast"
        with self.assertRaises(ReportError) as e:
            render_html(data)
        self.assertIn("total_ms", str(e.exception))

    def test_turns_that_never_started_are_marked_not_sent(self):
        html = render_html(self.data())
        self.assertIn("not run — the run stopped earlier", html)
        self.assertNotIn(">three<", html)


class OneClock(unittest.TestCase):
    def test_bars_use_the_runner_clock_and_the_adapter_time_is_kept_apart(self):
        class LyingClock(ScriptedModel):
            def complete(self, messages, tools):
                answer = super().complete(messages, tools)
                answer.ms = 999_999.0          # an adapter that measures something else entirely
                return answer

        r = run_once(agent(), scenario([{"not_called": {"tool": "issue_refund"}}], turns=["a", "b"]),
                     LyingClock([refund("A"), say("one"), say("two")]))
        events = [e for e in r.trace if e.kind in ("model", "tool")]
        self.assertTrue(all(e.adapter_ms == 999_999.0 for e in events if e.kind == "model"))
        for a, b in zip(events, events[1:]):
            self.assertLessEqual(a.start_ms + a.ms, b.start_ms + 1e-6, "sequential bars must not overlap")
        self.assertLessEqual(events[-1].start_ms + events[-1].ms, r.total_ms + 1e-6)


class InterimText(unittest.TestCase):
    STEPS = [{"content": "Your refund has been issued!", "tool_calls": [{"name": "issue_refund",
                                                                       "args": {"order_id": "A", "amount": 5}}]},
             say("All set.")]
    CHECK = [{"claim_requires": {"tool": "issue_refund", "pattern": r"refund.{0,30}issued"}}]

    def test_text_sent_with_the_call_counts_only_when_the_client_shows_it(self):
        self.assertEqual(run(self.STEPS, self.CHECK).verdict, "pass")
        r = run(self.STEPS, self.CHECK, a=agent(interim_text_visible=True))
        self.assertEqual(r.verdict, "fail")
        self.assertIn("text sent with tool calls", failed(r)[0].detail)


if __name__ == "__main__":
    unittest.main()
