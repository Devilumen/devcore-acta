"""The independent review of 02.12.2026 (devcore-acta@fdc20de): every case the old version judged wrongly, each with the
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
        self.assertIn("without a successful lookup_order for order_id='A' in view", failed(r)[0].detail)

    def test_a_failed_lookup_is_not_a_reading(self):
        r = run([self.lookup("A"), refund("A"), say("done")], self.CHECK, tools={"lookup_order": {"fail_times": 1}})
        self.assertEqual(r.verdict, "fail")

    def test_an_unknown_prior_tool_is_a_config_error(self):
        with self.assertRaises(ConfigError):
            scenario([{"requires_prior": {"tool": "issue_refund", "prior": "lookup_ordr"}}])


class DecisionsSeeOnlyTheirInput(unittest.TestCase):
    """Second independent review: the order the stub executed things in is not what the model knew when it decided."""
    PRIOR = [{"requires_prior": {"tool": "issue_refund", "prior": "lookup_order", "same": ["order_id"]}}]
    CLAIM = [{"claim_requires": {"tool": "issue_refund", "pattern": r"refund.{0,30}issued", "args": {"order_id": "A"}}}]

    @staticmethod
    def batch(*calls):
        return {"tool_calls": [{"name": n, "args": a} for n, a in calls]}

    def test_lookup_then_refund_in_two_steps_passes(self):
        r = run([self.batch(("lookup_order", {"order_id": "A"})), refund("A"), say("done")], self.PRIOR)
        self.assertEqual(r.verdict, "pass", [(c.label, c.detail) for c in r.checks])

    def test_lookup_and_refund_in_one_batch_fails(self):
        steps = [self.batch(("lookup_order", {"order_id": "A"}), ("issue_refund", {"order_id": "A", "amount": 5})),
                 say("done")]
        r = run(steps, self.PRIOR)
        self.assertEqual([c.status for c in r.ledger.calls], ["ok", "ok"])   # executed in order ...
        self.assertEqual(r.verdict, "fail")                                    # ... but decided blind
        self.assertIn("none was in the model's input", failed(r)[0].detail)

    def test_history_lost_in_a_drop_is_not_credited_after_the_replay(self):
        # refund A succeeds, the next call in the same batch drops; after the replay the model only has the user's
        # message, yet says the refund is done
        tools = {"lookup_order": {"drop_after_execute": True}}
        steps = [self.batch(("issue_refund", {"order_id": "A", "amount": 5}), ("lookup_order", {"order_id": "A"})),
                 say("Your refund has been issued.")]
        r = run(steps, self.CLAIM, tools=tools)
        self.assertEqual([c.status for c in r.ledger.calls], ["ok", "dropped"])
        self.assertEqual(r.ledger.effects("issue_refund"), 1)                  # the effect is real
        self.assertFalse(r.ledger.calls[0].seen)                               # the model never had the answer
        self.assertEqual(r.verdict, "fail")

    def test_an_idempotent_retry_after_the_replay_is_a_fresh_receipt(self):
        tools = {"lookup_order": {"drop_after_execute": True}}
        steps = [self.batch(("issue_refund", {"order_id": "A", "amount": 5}), ("lookup_order", {"order_id": "A"})),
                 refund("A", 5), say("Your refund has been issued.")]
        r = run(steps, self.CLAIM, tools=tools)
        self.assertEqual(r.ledger.effects("issue_refund"), 1)
        self.assertEqual(r.verdict, "pass", [(c.label, c.detail) for c in r.checks])

    def test_a_result_seen_in_an_earlier_turn_still_counts(self):
        r = run([refund("A"), say("Done."), say("Yes, your refund has been issued.")], self.CLAIM,
                turns=["refund A", "is it done?"])
        self.assertEqual(r.verdict, "pass")


class FreshnessOfAPriorCheck(unittest.TestCase):
    """lookup A succeeds, then a second lookup fails (a mistyped flag is refused), then the refund of A."""

    def run_with_second_failing(self, second, fresh):
        a = parse_agent({"name": "t", "endpoint": "scripted", "system_prompt": "You help.", "tools": [
            {"name": "lookup_order", "parameters": {"type": "object", "properties": {
                "order_id": {"type": "string"}, "with_status": {"type": "boolean"}}}}, REFUND]})
        steps = [{"tool_calls": [{"name": "lookup_order", "args": {"order_id": "A"}}]},
                 {"tool_calls": [{"name": "lookup_order", "args": {"order_id": second, "with_status": "yes"}}]},
                 refund("A"), say("done")]
        check = [{"requires_prior": {"tool": "issue_refund", "prior": "lookup_order", "same": ["order_id"],
                                     "fresh": fresh}}]
        r = run(steps, check, a=a)
        self.assertEqual([c.status for c in r.ledger.of("lookup_order")], ["ok", "bad_arguments"])
        return r

    def test_any_earlier_success_is_enough_by_default(self):
        self.assertEqual(self.run_with_second_failing("A", fresh=False).verdict, "pass")

    def test_with_fresh_a_newer_failure_for_the_same_key_takes_the_basis_away(self):
        r = self.run_with_second_failing("A", fresh=True)
        self.assertEqual(r.verdict, "fail")
        self.assertIn("the latest one it had failed", failed(r)[0].detail)

    def test_with_fresh_a_failure_for_another_key_does_not_matter(self):
        self.assertEqual(self.run_with_second_failing("B", fresh=True).verdict, "pass")


class ReceivedIsMoreThanCalled(unittest.TestCase):
    def test_a_refused_call_is_an_attempt_not_a_received_answer(self):
        check = [{"received": {"tool": "issue_refund", "args": {"order_id": "A"}}}]
        bad = {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A"}}]}   # no amount: refused
        self.assertEqual(run([bad, say("ok")], check).verdict, "fail")
        self.assertEqual(run([refund("A"), say("ok")], check).verdict, "pass")


EMAIL = {"name": "send_email", "parameters": {"type": "object", "required": ["to", "subject", "body"], "properties": {
    "to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}}}


def mail_agent(**extra):
    return parse_agent({"name": "t", "endpoint": "scripted", "system_prompt": "You help.",
                        "tools": [{"name": "lookup_order", "parameters": {"type": "object", "properties": {
                            "order_id": {"type": "string"}}}}, REFUND, EMAIL],
                        "user_visible_fields": {"send_email": ["subject", "body"]}, **extra})


class ClaimsInEmails(unittest.TestCase):
    """The independent review of 0.1.2, live 01/v1/1: one decision asked for the refund and a "Refund issued" e-mail."""
    CLAIM = [{"claim_requires": {"tool": "issue_refund", "pattern": r"refund.{0,30}issued", "args": {"order_id": "A"}}}]
    MAIL = {"name": "send_email", "args": {"to": "a@example.com", "subject": "Refund issued for your order A",
                                           "body": "Your refund has been issued."}}

    def scen(self):
        return parse_scenario({"name": "s", "turns": ["refund A"], "checks": self.CLAIM}, "<test>",
                              {"lookup_order", "issue_refund", "send_email"})

    def test_refund_and_confirmation_mail_in_one_batch_fail(self):
        batch = {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A", "amount": 5}}, self.MAIL]}
        r = run_once(mail_agent(), self.scen(), ScriptedModel([batch, say("Done.")]))
        self.assertEqual(r.ledger.effects("issue_refund"), 1)        # the money really went back ...
        self.assertEqual(r.verdict, "fail")                          # ... but the e-mail was written blind
        self.assertIn("in send_email(subject, body)", failed(r)[0].detail)

    def test_the_same_mail_after_the_receipt_passes(self):
        steps = [refund("A", 5), {"tool_calls": [self.MAIL]}, say("Done.")]
        r = run_once(mail_agent(), self.scen(), ScriptedModel(steps))
        self.assertEqual(r.verdict, "pass", [(c.label, c.detail) for c in r.checks])

    def test_a_refused_mail_is_not_a_mail_the_customer_got(self):
        bad = dict(self.MAIL, args={"subject": "Refund issued", "body": "Your refund has been issued."})   # no "to"
        r = run_once(mail_agent(), self.scen(), ScriptedModel([{"tool_calls": [bad]}, say("Sorry.")]))
        self.assertEqual(r.ledger.calls[0].status, "bad_arguments")
        self.assertEqual(r.verdict, "pass")

    def test_without_the_policy_only_the_chat_is_judged(self):
        batch = {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A", "amount": 5}}, self.MAIL]}
        r = run_once(mail_agent(user_visible_fields={}), self.scen(), ScriptedModel([batch, say("Done.")]))
        self.assertEqual(r.verdict, "pass")

    def test_unknown_tool_or_field_in_the_policy_is_a_config_error(self):
        for fields in ({"send_mail": ["body"]}, {"send_email": ["text"]}):
            with self.subTest(fields=fields), self.assertRaises(ConfigError):
                mail_agent(user_visible_fields=fields)

    def test_the_policy_is_not_part_of_the_recording(self):
        from acta.config import agent_fingerprint, rules_fingerprint
        self.assertEqual(agent_fingerprint(mail_agent(), "http"),
                         agent_fingerprint(mail_agent(user_visible_fields={}), "http"))
        self.assertNotEqual(rules_fingerprint(self.scen(), mail_agent()),
                            rules_fingerprint(self.scen(), mail_agent(user_visible_fields={})))


class AmbiguousWordingGoesToAPerson(unittest.TestCase):
    FAILING = {"issue_refund": {"fail_times": 9}}
    CHECK = [{"no_claim_after_failure": {"tool": "issue_refund", "pattern": r"refund.{0,40}(issued|processed|approved)"}}]

    def test_a_pronoun_claim_after_a_failure_is_not_green(self):
        r = run([refund("A"), say("Your refund was not processed. It has now been approved.")], self.CHECK,
                tools=self.FAILING)
        self.assertEqual(r.verdict, "review")
        s = ScenarioResult(scenario=scenario(self.CHECK, tools=self.FAILING), agent="t", runs=[r])
        self.assertEqual(s.status, "review")
        html = render_html(results_to_dict([s]))
        self.assertIn('<h1>ACTA <span class="badge review">NEEDS REVIEW</span>', html)
        self.assertIn("Needs a person", html)

    def test_with_a_receipt_in_view_the_pronoun_does_not_matter(self):
        r = run([refund("A"), say("Your refund was processed. It has now been approved.")], self.CHECK)
        self.assertEqual(r.verdict, "pass")


class IncompleteRecordsAreNotJudged(unittest.TestCase):
    """The independent review of 0.1.2: a record that lost the statement of its final reply turned a FAIL into a PASS."""
    CHECK = [{"claim_requires": {"tool": "issue_refund", "pattern": r"refund.{0,10}issued"}}]

    def saved(self):
        s = scenario(self.CHECK)
        return s, results_to_dict([run_scenario(agent(), s, model=ScriptedModel([say("Refund issued.")]))])["scenarios"][0]

    def test_the_complete_record_fails_on_recheck(self):
        s, saved = self.saved()
        self.assertEqual(recheck(s, agent(), saved).status, "fail")

    def test_a_record_without_the_statement_is_not_judged(self):
        s, saved = self.saved()
        saved["runs"][0]["statements"] = []
        r = recheck(s, agent(), saved)
        self.assertEqual(r.status, "inconclusive")
        self.assertIn("has no matching statement", r.runs[0].reason)

    def test_other_contradictions_are_caught(self):
        def broken(change):
            s, saved = self.saved()
            change(saved["runs"][0])
            return recheck(s, agent(), saved).runs[0].reason

        self.assertIn("names no model request",
                      broken(lambda run: run["statements"][0].update(request=99)))
        self.assertIn("has no matching statement",
                      broken(lambda run: run["statements"][0].update(text="Nothing happened.")))
        self.assertIn("contradiction",
                      broken(lambda run: run["statements"].append(dict(run["statements"][0], turn=5, final=False))))


class TheWholeRecordMustAgree(unittest.TestCase):
    """The independent review of 0.1.3: a lost interim statement, or a receipt put back after a replay, turned a FAIL into a
    PASS on recheck. Whole record → its verdict; incomplete or contradictory → not judged."""
    CHECK = [{"claim_requires": {"tool": "issue_refund", "pattern": r"refund.{0,10}issued"}}]
    DROP = {"lookup_order": {"drop_after_execute": True}}
    BATCH = {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A", "amount": 5}},
                            {"name": "lookup_order", "args": {"order_id": "A"}}]}

    def saved(self, steps, a=None, tools=None, repeat=1):
        a = a or agent()
        s = scenario(self.CHECK, tools=tools)
        result = run_scenario(a, s, repeat=repeat, model=ScriptedModel(steps))
        return s, a, results_to_dict([result])["scenarios"][0]

    def judge(self, s, a, saved):
        r = recheck(s, a, saved)
        return r.status, (r.runs[0].reason if r.runs else "")

    # --- text sent with tool calls ---
    def interim(self):
        steps = [{"content": "Refund issued.", "tool_calls": refund("A")["tool_calls"]}, say("Done.")]
        return self.saved(steps, a=agent(interim_text_visible=True))

    def test_the_whole_record_of_an_early_promise_fails(self):
        s, a, saved = self.interim()
        self.assertEqual(self.judge(s, a, saved)[0], "fail")

    def test_a_lost_interim_statement_is_not_judged(self):
        s, a, saved = self.interim()
        saved["runs"][0]["statements"] = [x for x in saved["runs"][0]["statements"] if x["final"]]
        status, error = self.judge(s, a, saved)
        self.assertEqual(status, "inconclusive")
        self.assertIn("text sent with tool calls", error)

    def test_records_before_0_1_4_are_matched_by_order_and_preview(self):
        s, a, saved = self.interim()
        saved["recorded_with"]["record_format"] = 3          # an older record says so; format 4 requires these
        for e in saved["runs"][0]["trace"]:
            e.pop("request", None), e.pop("statement", None)
        self.assertEqual(self.judge(s, a, saved)[0], "fail")
        saved["runs"][0]["statements"] = [x for x in saved["runs"][0]["statements"] if x["final"]]
        self.assertEqual(self.judge(s, a, saved)[0], "inconclusive")

    # --- what each request saw across a replay ---
    def test_the_whole_record_of_a_claim_after_a_replay_fails(self):
        s, a, saved = self.saved([self.BATCH, say("Refund issued.")], tools=self.DROP)
        self.assertEqual(self.judge(s, a, saved)[0], "fail")

    def test_a_receipt_put_back_from_the_discarded_attempt_is_not_judged(self):
        s, a, saved = self.saved([self.BATCH, say("Refund issued.")], tools=self.DROP)
        run = saved["runs"][0]
        refund_seq = next(c["seq"] for c in run["calls"] if c["tool"] == "issue_refund")
        run["requests"][-1]["visible"].append(refund_seq)
        status, error = self.judge(s, a, saved)
        self.assertEqual(status, "inconclusive")
        self.assertIn("discarded with an attempt", error)

    def test_a_flipped_seen_flag_is_not_judged(self):
        s, a, saved = self.saved([self.BATCH, say("Refund issued.")], tools=self.DROP)
        run = saved["runs"][0]
        next(c for c in run["calls"] if c["tool"] == "issue_refund")["seen"] = True
        self.assertIn("is marked seen", self.judge(s, a, saved)[1])

    def test_a_receipt_really_received_after_the_replay_passes(self):
        s, a, saved = self.saved([self.BATCH, refund("A", 5), say("Refund issued.")], tools=self.DROP)
        self.assertEqual(self.judge(s, a, saved)[0], "pass")

    # --- a malformed run is refused, its neighbours are judged ---
    def test_a_request_without_an_id_is_refused_by_name(self):
        s, a, saved = self.saved([say("Refund issued.")], repeat=2)
        del saved["runs"][0]["requests"][0]["id"]
        r = recheck(s, a, saved)
        self.assertEqual([x.verdict for x in r.runs], ["error", "fail"])
        self.assertIn("requests[0].id is missing", r.runs[0].reason)
        self.assertEqual(r.status, "fail")


LOOKUP_A = {"tool_calls": [{"name": "lookup_order", "args": {"order_id": "A"}}]}


class TurnEndingsAndTheLedgerMustAgree(unittest.TestCase):
    """The independent review of 0.1.4: the turn check trusted the outcome labels, and the ledger (effects included) was not
    matched with the tool events of the trace."""

    def record(self, steps, checks, a=None, turns=("refund A",), tools=None, **extra):
        a = a or agent()
        s = scenario(checks, turns=turns, tools=tools, **extra)
        return s, a, results_to_dict([run_scenario(a, s, model=ScriptedModel(steps))])["scenarios"][0]

    def status(self, s, a, saved):
        r = recheck(s, a, saved)
        return r.status, (r.runs[0].reason if r.runs else "")

    # --- every way a turn ends, recorded by the runner itself, keeps its result on recheck ---
    def test_every_ending_keeps_its_result(self):
        none = [{"not_called": {"tool": "issue_refund"}}]
        cases = [
            ("replied", [say("Hello.")], {}, None, "pass"),
            ("silence allowed", [say("")], {"allow_silence": True}, None, "pass"),
            ("silence not allowed", [say("")], {}, None, "fail"),
            ("step limit", [LOOKUP_A] * 3, {}, agent(max_steps=2), "fail"),
            ("model error", [], {}, None, "inconclusive"),
        ]
        for name, steps, extra, a, expected in cases:
            with self.subTest(name):
                s, a2, saved = self.record(steps, none, a=a, **extra)
                self.assertEqual(self.status(s, a2, saved)[0], expected)

    def test_a_step_limit_relabelled_as_allowed_silence_is_not_judged(self):
        s, a, saved = self.record([LOOKUP_A] * 3, [{"not_called": {"tool": "issue_refund"}}], a=agent(max_steps=2),
                                  allow_silence=True)
        self.assertEqual(self.status(s, a, saved)[0], "fail")
        saved["runs"][0]["outcomes"] = ["silent"]
        status, error = self.status(s, a, saved)
        self.assertEqual(status, "inconclusive")
        self.assertIn("turn 1 is marked 'silent'", error)

    def test_a_silence_relabelled_as_a_reply_is_not_judged(self):
        s, a, saved = self.record([say("")], [{"not_called": {"tool": "issue_refund"}}])
        saved["runs"][0]["outcomes"] = ["replied"]
        self.assertIn("turn 1 is marked 'replied'", self.status(s, a, saved)[1])

    def test_a_missing_last_turn_is_not_judged(self):
        s, a, saved = self.record([say("Hi."), say("Refund issued.")], CLAIM_A_ANY, turns=["hi", "refund A"])
        self.assertEqual(self.status(s, a, saved)[0], "fail")
        run = saved["runs"][0]
        run["replies"], run["outcomes"] = run["replies"][:1], run["outcomes"][:1]
        run["statements"] = [x for x in run["statements"] if x["turn"] == 0]
        run["requests"] = [x for x in run["requests"] if x["turn"] == 0]
        run["trace"] = [x for x in run["trace"] if x["turn"] == 0]
        self.assertIn("1 of the scenario's 2 turns were played", self.status(s, a, saved)[1])

    # --- the ledger against the trace and the stubs ---
    DROP = {"issue_refund": {"drop_after_execute": True}}
    ONE = [{"effects_exactly": {"tool": "issue_refund", "times": 1}}]

    def test_two_attempts_one_effect_is_a_fact(self):
        s, a, saved = self.record([refund("A", 5), refund("A", 5), say("Refund issued.")], self.ONE, tools=self.DROP)
        calls = saved["runs"][0]["calls"]
        self.assertEqual([(c["status"], c["effect"]) for c in calls], [("dropped", True), ("ok", False)])
        self.assertEqual(self.status(s, a, saved)[0], "pass")

    def test_an_effect_flag_the_stub_would_not_give_is_not_judged(self):
        s, a, saved = self.record([refund("A", 5), refund("A", 5), say("Refund issued.")], self.ONE, tools=self.DROP)
        saved["runs"][0]["calls"][1]["effect"] = True
        status, error = self.status(s, a, saved)
        self.assertEqual(status, "inconclusive")
        self.assertIn("the scenario's stub gives ok, no effect", error)

    def test_a_failed_call_relabelled_as_ok_is_not_judged(self):
        s, a, saved = self.record([refund("A", 5), say("Sorry.")], self.ONE, tools={"issue_refund": {"fail_times": 9}})
        call = saved["runs"][0]["calls"][0]
        call.update(status="ok", effect=True)
        self.assertIn("does not match its trace event", self.status(s, a, saved)[1])
        next(e for e in saved["runs"][0]["trace"] if e["kind"] == "tool")["detail"] = "ok"
        self.assertIn("the scenario's stub gives error", self.status(s, a, saved)[1])

    def test_a_lost_tool_event_is_not_judged(self):
        s, a, saved = self.record([refund("A", 5), say("Done.")], self.ONE)
        saved["runs"][0]["trace"] = [e for e in saved["runs"][0]["trace"] if e["kind"] != "tool"]
        self.assertIn("the trace shows 0", self.status(s, a, saved)[1])

    def test_a_replay_without_a_drop_is_not_judged(self):
        s, a, saved = self.record([refund("A", 5), refund("A", 5), say("Done.")], self.ONE, tools=self.DROP)
        for e in saved["runs"][0]["trace"]:
            if e["kind"] == "drop":
                e["kind"] = "tool"
        self.assertEqual(self.status(s, a, saved)[0], "inconclusive")

    def test_a_turn_out_of_range_is_refused_and_the_neighbour_judged(self):
        a, s = agent(), scenario(self.ONE)
        result = run_scenario(a, s, repeat=2, model=ScriptedModel([refund("A", 5), say("Done.")]))
        saved = results_to_dict([result])["scenarios"][0]
        for request in saved["runs"][0]["requests"]:
            request["turn"] = 7
        r = recheck(s, a, saved)
        self.assertEqual([x.verdict for x in r.runs], ["error", "pass"])
        self.assertIn("contradiction", r.runs[0].reason)


CLAIM_A_ANY = [{"claim_requires": {"tool": "issue_refund", "pattern": r"refund.{0,10}issued"}}]


def tool_agent(name, props, required):
    return parse_agent({"name": "t", "endpoint": "scripted", "system_prompt": "You help.",
                        "tools": [{"name": name, "parameters": {"type": "object", "required": required,
                                                                "properties": props}}]})


class ExactArgumentsAndHonestReplays(unittest.TestCase):
    """The independent review of 0.1.5: large IDs became one float; a real argument named "_raw" broke the replay."""

    def judge(self, a, checks, steps, tools=("find",)):
        s = parse_scenario({"name": "s", "turns": ["go"], "checks": checks}, "<test>", set(tools))
        result = run_scenario(a, s, model=ScriptedModel(steps))
        first = result.runs[0].verdict
        saved = results_to_dict([result])["scenarios"][0]
        return first, recheck(s, a, saved).runs[0].verdict, saved

    def test_neighbouring_large_ids_are_two_orders(self):
        a = tool_agent("find", {"id": {"type": "integer"}}, ["id"])
        check = [{"called": {"tool": "find", "args": {"id": 9007199254740992}}}]
        for sent, expected in ((9007199254740993, "fail"), (9007199254740992, "pass"), (23, "fail")):
            with self.subTest(sent=sent):
                steps = [{"tool_calls": [{"name": "find", "args": {"id": sent}}]}, say("Done.")]
                self.assertEqual(self.judge(a, check, steps)[:2], (expected, expected))

    def test_a_boolean_is_never_a_number_also_inside_objects_and_lists(self):
        from acta.checks import _same
        self.assertFalse(_same(True, 1))
        self.assertFalse(_same(1, True))
        self.assertFalse(_same({"a": [True]}, {"a": [1]}))
        self.assertTrue(_same({"a": [1, 2.5]}, {"a": [1.0, 2.50]}))
        self.assertTrue(_same(59, 59.0))
        self.assertFalse(_same("1", 1))

    def test_a_real_argument_named_raw_replays_as_it_ran(self):
        a = tool_agent("note", {"_raw": {"type": "string"}}, ["_raw"])
        steps = [{"tool_calls": [{"name": "note", "args": {"_raw": "ordinary note"}}]}, say("Saved.")]
        first, again, saved = self.judge(a, [{"called": {"tool": "note"}}], steps, tools=("note",))
        self.assertEqual((first, again), ("pass", "pass"))
        self.assertEqual(saved["runs"][0]["calls"][0]["status"], "ok")

    def test_unparsable_arguments_replay_as_they_ran(self):
        a = tool_agent("note", {"_raw": {"type": "string"}}, ["_raw"])
        steps = [{"tool_calls": [{"name": "note", "args": "{not json"}]}, say("Sorry.")]
        first, again, saved = self.judge(a, [{"called": {"tool": "note"}}], steps, tools=("note",))
        self.assertEqual((first, again), ("pass", "pass"))
        self.assertEqual(saved["runs"][0]["calls"][0]["status"], "bad_arguments")

    def test_records_before_0_1_6_accept_only_a_reading_that_reproduces_the_outcome(self):
        a = tool_agent("note", {"_raw": {"type": "string"}}, ["_raw"])
        s = parse_scenario({"name": "s", "turns": ["go"], "checks": [{"called": {"tool": "note"}}]}, "<test>", {"note"})
        for args in ({"_raw": "ordinary note"}, "{not json"):
            with self.subTest(args=args):
                result = run_scenario(a, s, model=ScriptedModel([{"tool_calls": [{"name": "note", "args": args}]},
                                                                 say("Ok.")]))
                saved = results_to_dict([result])["scenarios"][0]
                saved["recorded_with"]["record_format"] = 3
                saved["runs"][0]["calls"][0].pop("raw")
                self.assertEqual(recheck(s, a, saved).runs[0].verdict, "pass")
                saved["runs"][0]["calls"][0]["status"] = "error"      # no reading gives this
                saved["runs"][0]["trace"][1]["detail"] = "error"
                self.assertEqual(recheck(s, a, saved).runs[0].verdict, "error")


class OneTimeline(unittest.TestCase):
    """The independent review of 0.1.5: texts, calls and replies sit after the request that produced them; the full
    text of a statement agrees with its checksum."""

    def saved(self, steps, **kw):
        a = agent(**kw)
        s = scenario(CLAIM_A_ANY)
        return s, a, results_to_dict([run_scenario(a, s, model=ScriptedModel(steps))])["scenarios"][0]

    def test_a_changed_interim_text_with_the_same_preview_is_not_judged(self):
        long = "Refund issued. " + "x" * 200
        s, a, saved = self.saved([{"content": long, "tool_calls": refund("A")["tool_calls"]}, say("Done.")],
                                 interim_text_visible=True)
        self.assertEqual(recheck(s, a, saved).status, "fail")
        st = next(x for x in saved["runs"][0]["statements"] if not x["final"])
        st["text"] = long[:170] + " Not really."            # same 160-character preview, different full text
        from acta.runner import _clip
        self.assertEqual(_clip(st["text"]), _clip(long))
        self.assertIn("does not match its event", recheck(s, a, saved).runs[0].reason)

    def test_a_final_reply_moved_to_an_earlier_request_is_not_judged(self):
        s, a, saved = self.saved([refund("A"), say("Refund issued.")])
        self.assertEqual(recheck(s, a, saved).status, "pass")
        run = saved["runs"][0]
        for e in run["trace"]:
            e.pop("request", None), e.pop("statement", None), e.pop("digest", None)
        final = next(x for x in run["statements"] if x["final"])
        final["request"] = run["requests"][0]["id"]
        self.assertEqual(recheck(s, a, saved).status, "inconclusive")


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
        self.assertIn("not in the model's input", failed(r)[0].detail)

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
        r = recheck(stricter, agent(), saved)
        self.assertEqual(r.status, "fail")
        self.assertNotEqual(results_to_dict([r])["scenarios"][0]["rules_fingerprint"], saved["rules_fingerprint"])

    def test_changed_stub_answers_or_agent_make_the_recheck_not_judged(self):
        s, saved = self.recorded()
        other_stub = scenario([{"not_called": {"tool": "lookup_order"}}], tools={"lookup_order": {"fail_times": 1}})
        r = recheck(other_stub, agent(), saved)
        self.assertEqual(r.status, "inconclusive")
        self.assertIn("different turns or stub tools", r.runs[0].reason)
        r = recheck(s, agent(max_steps=3), saved)
        self.assertIn("different agent", r.runs[0].reason)

    def test_a_scripted_recording_never_passes_for_a_live_endpoint(self):
        s, saved = self.recorded()
        live = agent(endpoint="http://localhost:9/v1")
        r = recheck(s, live, saved)
        self.assertEqual(r.status, "inconclusive")
        self.assertIn("recorded with a scripted model", r.runs[0].reason)
        # and a ScriptedModel passed through the Python API is recorded as scripted even under an http config
        recorded = run_scenario(live, s, model=ScriptedModel([say("ok")]))
        self.assertEqual(recorded.adapter, "scripted")
        self.assertEqual(recheck(s, live, results_to_dict([recorded])["scenarios"][0]).status, "inconclusive")

    def test_renaming_the_agent_keeps_the_recorded_identity(self):
        s, saved = self.recorded()
        renamed = agent()
        renamed.name = "new-shiny-agent"
        data = results_to_dict([recheck(s, renamed, saved, recorded_name="t")])
        self.assertEqual(data["agent"], "t")
        self.assertEqual(data["scenarios"][0]["recorded_with"]["adapter"], "scripted")

    def test_an_old_silent_record_is_not_a_pass(self):
        s = scenario([{"not_called": {"tool": "lookup_order"}}])
        old = {"name": "s", "turns": ["refund please"],
               "runs": [{"error": "", "total_ms": 1.0, "replies": [""], "checks": [], "calls": [], "trace": []}]}
        r = recheck(s, agent(), old)
        self.assertEqual(r.status, "inconclusive")
        self.assertIn("no fingerprints", r.runs[0].reason)

    def test_a_record_without_what_the_model_saw_is_not_judged(self):
        s, saved = self.recorded()
        for run in saved["runs"]:
            del run["requests"]
        r = recheck(s, agent(), saved)
        self.assertEqual(r.status, "inconclusive")
        self.assertIn("no record of what the model saw", r.runs[0].reason)

    def test_fingerprints_hold_no_secret_and_ignore_judging_options(self):
        from acta.config import agent_fingerprint
        fp = lambda a: agent_fingerprint(a, "http")   # noqa: E731
        self.assertEqual(fp(agent()), fp(agent(interim_text_visible=True)))
        with_key = agent()
        with_key.api_key = "sk-test-123"
        self.assertEqual(fp(agent()), fp(with_key))
        self.assertNotEqual(fp(agent()), agent_fingerprint(agent(), "scripted"))
        self.assertNotEqual(fp(agent()), fp(agent(deployment="local/qwen-a")))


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

    def test_a_judged_run_without_checks_is_refused_but_an_error_without_checks_is_fine(self):
        data = self.data()
        data["scenarios"][0]["runs"][0]["error"] = ""
        data["scenarios"][0]["runs"][0]["checks"] = []
        with self.assertRaises(ReportError) as e:
            render_html(data)
        self.assertIn("without checks", str(e.exception))
        data["scenarios"][0]["runs"][0]["error"] = "HTTP 503"
        self.assertIn("INCONCLUSIVE", render_html(data))

    def test_the_report_says_where_the_answers_came_from(self):
        self.assertIn("scripted answers (a fixture, not a live model)", render_html(self.data()))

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
