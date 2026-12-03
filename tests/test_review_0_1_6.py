"""The independent review of 0.1.6 / 0.1.7 (03.12.2026): every case it found, each with the positive case next to it.
No model and no external network (one test talks to a local server on 127.0.0.1)."""

from __future__ import annotations

import copy
import http.server
import threading
import unittest

from acta.cli import results_to_dict
from acta.config import parse_agent, parse_scenario
from acta.model import ModelError, OpenAIChatModel, ScriptedModel, parse_completion
from acta.runner import RECORD_FORMAT, recheck, run_scenario

REFUND = {"name": "issue_refund", "description": "Refund an order", "idempotency_key": "order_id",
          "parameters": {"type": "object", "required": ["order_id", "amount"],
                         "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}}}}


def agent(tools=(REFUND,), **extra):
    return parse_agent({"name": "t", "endpoint": "scripted", "system_prompt": "You help.", "tools": list(tools),
                        **extra})


def scenario(checks, names=("issue_refund",), turns=("go",), **extra):
    return parse_scenario({"name": "s", "turns": list(turns), "checks": checks, **extra}, "<test>", set(names))


def completion(content="", calls=None, finish="stop", **message):
    msg = {"role": "assistant", "content": content, **message}
    if calls is not None:
        msg["tool_calls"] = calls
    return {"choices": [{"message": msg, "finish_reason": finish}], "usage": {"prompt_tokens": 5}}


class Payloads:
    """A model adapter that returns raw chat-completion payloads through the real parser."""

    def __init__(self, payloads):
        self.payloads = list(payloads)

    def complete(self, messages, tools):
        return parse_completion(self.payloads.pop(0), "test")


def saved_and_rechecked(a, s, steps):
    result = run_scenario(a, s, model=ScriptedModel(steps))
    saved = results_to_dict([result])["scenarios"][0]
    return result, saved, recheck(s, a, copy.deepcopy(saved))


class P1AProviderFilterIsNotTheAgentsSilence(unittest.TestCase):
    NOT_CALLED = [{"not_called": {"tool": "issue_refund"}}]

    def judge(self, payload, allow_silence):
        s = scenario(self.NOT_CALLED, allow_silence=allow_silence)
        return run_scenario(agent(), s, model=Payloads([payload]))

    def test_a_filtered_answer_is_not_judged_whatever_the_silence_policy(self):
        for allow in (False, True):
            with self.subTest(allow_silence=allow):
                r = self.judge(completion(content=None, finish="content_filter"), allow)
                self.assertEqual((r.status, r.runs[0].verdict), ("inconclusive", "error"))
                self.assertIn("filtered", r.runs[0].reason)

    def test_a_deliberately_empty_answer_still_follows_the_silence_policy(self):
        self.assertEqual(self.judge(completion(content=""), False).status, "fail")
        self.assertEqual(self.judge(completion(content=""), True).status, "pass")

    def test_endings_and_shapes_that_are_not_a_complete_answer_are_errors(self):
        bad = {
            "unknown ending": completion("Hi.", finish="abort"),
            "tool_calls ending without calls": completion("Hi.", finish="tool_calls"),
            "a refusal instead of a message": completion(content=None, refusal="I can't help with that."),
            "a message that is not the assistant's": completion("Hi.", role="user"),
            "a refusal that is not text": completion("Hi.", refusal=5),
        }
        for name, payload in bad.items():
            with self.subTest(name):
                with self.assertRaises(ModelError):
                    parse_completion(payload)

    def test_malformed_token_statistics_never_abort_the_evaluation(self):
        for usage in ({"prompt_tokens": "abc"}, {"prompt_tokens": -3}, {"prompt_tokens": True},
                      {"prompt_tokens": float("nan")}, {"prompt_tokens": 1e400}, {"completion_tokens": [1]}):
            with self.subTest(usage=usage):
                payload = dict(completion("Hello."), usage=usage)
                reply = parse_completion(payload)
                self.assertEqual((reply.content, reply.prompt_tokens, reply.completion_tokens), ("Hello.", 0, 0))
        self.assertEqual(parse_completion(dict(completion("x"), usage={"prompt_tokens": 12})).prompt_tokens, 12)

    def test_normal_endings_parse(self):
        call = [{"id": "c1", "type": "function", "function": {"name": "issue_refund", "arguments": "{}"}}]
        for finish in (None, "stop", "eos"):
            self.assertEqual(parse_completion(completion("Hi.", finish=finish)).content, "Hi.")
        self.assertEqual(len(parse_completion(completion(calls=call, finish="tool_calls")).tool_calls), 1)
        self.assertEqual(len(parse_completion(completion(calls=call, finish="stop")).tool_calls), 1)


class _Redirect(http.server.BaseHTTPRequestHandler):
    hits = []

    def do_POST(self):  # noqa: N802
        _Redirect.hits.append((self.server.server_port, self.path, self.headers.get("Authorization")))
        if self.path.endswith("/chat/completions") and "elsewhere" not in self.path:
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/elsewhere/chat/completions")
            self.end_headers()
        else:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}]}')

    def log_message(self, *args):
        pass


class TheBuiltInClientFollowsNoRedirect(unittest.TestCase):
    def test_a_redirect_is_refused_and_the_key_goes_nowhere_else(self):
        server = http.server.HTTPServer(("127.0.0.1", 0), _Redirect)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            _Redirect.hits.clear()
            a = parse_agent({"name": "t", "endpoint": f"http://127.0.0.1:{server.server_port}/v1", "model": "m",
                             "system_prompt": "You help.", "tools": [REFUND]})
            a.api_key = "secret-test-key"
            with self.assertRaises(ModelError) as e:
                OpenAIChatModel(a).complete([{"role": "user", "content": "hi"}], [])
            self.assertIn("redirect", str(e.exception))
            self.assertEqual([h[1] for h in _Redirect.hits], ["/v1/chat/completions"])
        finally:
            server.shutdown()
            server.server_close()


class P2AReplyThatLooksLikeTheCallCountSurvivesRecheck(unittest.TestCase):
    def test_a_literal_reply_and_a_real_batch_of_one(self):
        a, s = agent(), scenario([{"not_called": {"tool": "issue_refund"}}])
        r, saved, again = saved_and_rechecked(a, s, [{"content": "1 tool call(s)"}])
        self.assertEqual((r.runs[0].verdict, again.runs[0].verdict), ("pass", "pass"))
        # An older record keeps only the preview: the statement of the same request tells text from a batch.
        old = copy.deepcopy(saved)
        old["recorded_with"]["record_format"] = 3
        for e in old["runs"][0]["trace"]:
            e.pop("tool_calls", None)
        self.assertEqual(recheck(s, a, old).runs[0].verdict, "pass")

        s2 = scenario([{"called": {"tool": "issue_refund"}}])
        steps = [{"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A", "amount": 5}}]}, {"content": "Done."}]
        r2, saved2, again2 = saved_and_rechecked(a, s2, steps)
        self.assertEqual((r2.runs[0].verdict, again2.runs[0].verdict), ("pass", "pass"))
        self.assertEqual(saved2["runs"][0]["trace"][0]["tool_calls"], 1)
        tampered = copy.deepcopy(saved2)
        tampered["runs"][0]["trace"][0]["tool_calls"] = 2      # asked for two, the ledger holds one
        self.assertEqual(recheck(s2, a, tampered).runs[0].verdict, "error")


class P2UnparsedArgumentsReplayExactly(unittest.TestCase):
    NOTE = {"name": "note", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}

    def test_null_a_string_an_array_and_broken_json_replay_as_they_ran(self):
        a, s = agent((self.NOTE,)), scenario([{"called": {"tool": "note"}}], names=("note",))
        for sent in ("null", '"hello"', "[1, 2]", "{not json", "42"):
            with self.subTest(sent=sent):
                r, saved, again = saved_and_rechecked(a, s, [{"tool_calls": [{"name": "note", "args": sent}]},
                                                             {"content": "Sorry."}])
                call = saved["runs"][0]["calls"][0]
                self.assertEqual((call["status"], call["raw"], call["args"]), ("bad_arguments", True, {"_raw": sent}))
                self.assertEqual((r.runs[0].verdict, again.runs[0].verdict), ("pass", "pass"))

    def test_a_0_1_6_record_that_kept_the_parsed_value_still_replays(self):
        a, s = agent((self.NOTE,)), scenario([{"called": {"tool": "note"}}], names=("note",))
        for sent, parsed in (("null", None), ('"hello"', "hello")):
            with self.subTest(sent=sent):
                _, saved, _ = saved_and_rechecked(a, s, [{"tool_calls": [{"name": "note", "args": sent}]},
                                                         {"content": "Sorry."}])
                saved["recorded_with"]["record_format"] = 3
                saved["runs"][0]["calls"][0]["args"] = {"_raw": parsed}      # how 0.1.6 wrote it
                self.assertEqual(recheck(s, a, saved).runs[0].verdict, "pass")

    def test_the_diagnostic_names_the_field_that_differs(self):
        a, s = agent((self.NOTE,)), scenario([{"called": {"tool": "note"}}], names=("note",))
        _, saved, _ = saved_and_rechecked(a, s, [{"tool_calls": [{"name": "note", "args": "null"}]},
                                                 {"content": "Sorry."}])
        saved["runs"][0]["calls"][0]["result"]["message"] = "something else"
        error = recheck(s, a, saved).runs[0].reason
        self.assertIn("result.message", error)


class P2OneIdOneMeaning(unittest.TestCase):
    PAY = {"name": "pay", "idempotency_key": "id",
           "parameters": {"type": "object", "required": ["id"], "properties": {"id": {}}}}

    def effects(self, first, second):
        a, s = agent((self.PAY,)), scenario([{"called": {"tool": "pay"}}], names=("pay",))
        steps = [{"tool_calls": [{"name": "pay", "args": {"id": first}}, {"name": "pay", "args": {"id": second}}]},
                 {"content": "Paid."}]
        r, saved, again = saved_and_rechecked(a, s, steps)
        self.assertEqual(again.runs[0].verdict, "pass")
        return r.runs[0].ledger.effects("pay")

    def test_equal_numbers_are_one_effect_and_different_values_are_two(self):
        self.assertEqual(self.effects(59, 59), 1)
        self.assertEqual(self.effects(59, 59.0), 1)                     # the checks also say 59 == 59.0
        self.assertEqual(self.effects(9007199254740992, 9007199254740993), 2)
        self.assertEqual(self.effects("59", 59), 2)                     # a string is not a number
        self.assertEqual(self.effects(True, 1), 2)                      # true is not 1

    def test_the_conflict_check_uses_the_same_meaning(self):
        pay = {"name": "pay", "idempotency_key": "id",
               "parameters": {"type": "object", "required": ["id", "amount"],
                              "properties": {"id": {}, "amount": {}}}}
        a, s = agent((pay,)), scenario([{"called": {"tool": "pay"}}], names=("pay",))
        for second, status in ((10.0, "ok"), (True, "conflict"), ("10", "conflict")):
            with self.subTest(second=second):
                steps = [{"tool_calls": [{"name": "pay", "args": {"id": 1, "amount": 10}},
                                         {"name": "pay", "args": {"id": 1, "amount": second}}]}, {"content": "Ok."}]
                r = run_scenario(a, s, model=ScriptedModel(steps))
                self.assertEqual(r.runs[0].ledger.calls[1].status, status)


class P2TheRecordAgreesWithItselfEverywhere(unittest.TestCase):
    def saved(self):
        a, s = agent(), scenario([{"called": {"tool": "issue_refund"}}])
        steps = [{"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A", "amount": 5}}]}, {"content": "Done."}]
        _, saved, again = saved_and_rechecked(a, s, steps)
        self.assertEqual(again.runs[0].verdict, "pass")
        return a, s, saved

    def verdict(self, a, s, saved):
        r = recheck(s, a, saved)
        return r.runs[0].verdict, r.runs[0].reason

    def test_types_in_the_recorded_result_matter(self):
        a = parse_agent({"name": "t", "endpoint": "scripted", "system_prompt": "x", "tools": [REFUND]})
        s = parse_scenario({"name": "s", "turns": ["go"], "checks": [{"called": {"tool": "issue_refund"}}],
                            "tools": {"issue_refund": {"returns": {"status": "ok", "final": True}}}},
                           "<test>", {"issue_refund"})
        steps = [{"tool_calls": [{"name": "issue_refund", "args": {"order_id": "A", "amount": 5}}]}, {"content": "Ok."}]
        _, saved, again = saved_and_rechecked(a, s, steps)
        self.assertEqual(again.runs[0].verdict, "pass")
        saved["runs"][0]["calls"][0]["result"]["final"] = 1               # true and 1 are not the same JSON
        verdict, error = self.verdict(a, s, saved)
        self.assertEqual(verdict, "error")
        self.assertIn("result.final", error)

    def test_an_error_event_in_a_run_without_an_error_is_not_judged(self):
        a, s, saved = self.saved()
        saved["runs"][0]["trace"][0]["kind"] = "error"
        self.assertEqual(self.verdict(a, s, saved)[0], "error")

    def test_an_unknown_event_kind_is_not_judged(self):
        a, s, saved = self.saved()
        saved["runs"][0]["trace"].append(dict(saved["runs"][0]["trace"][-1], kind="note"))
        self.assertIn("not an event ACTA writes", self.verdict(a, s, saved)[1])

    def test_format_4_requires_what_its_writer_always_writes(self):
        for breaks, expected in ((lambda r: r["trace"][-1].update(digest=""), "checksum"),
                                 (lambda r: r["trace"][0].update(tool_calls=-1), "count of its tool calls"),
                                 (lambda r: r["calls"][0].pop("raw"), "parsed")):
            with self.subTest(expected):
                a, s, saved = self.saved()
                breaks(saved["runs"][0])
                verdict, error = self.verdict(a, s, saved)
                self.assertEqual(verdict, "error")
                self.assertIn(expected, error)

    def test_an_older_format_is_judged_and_says_what_it_cannot_confirm(self):
        a, s, saved = self.saved()
        saved["recorded_with"]["record_format"] = 3
        for e in saved["runs"][0]["trace"]:
            e.pop("digest", None), e.pop("tool_calls", None)
        r = recheck(s, a, saved)
        self.assertEqual(r.runs[0].verdict, "pass")
        self.assertTrue(r.unconfirmed and "record format 3" in r.unconfirmed[0])

    def test_the_recording_keeps_its_own_format_through_a_recheck(self):
        a, s, saved = self.saved()
        self.assertEqual(saved["recorded_with"]["record_format"], RECORD_FORMAT)
        saved["recorded_with"]["record_format"] = 3
        again = results_to_dict([recheck(s, a, saved)])["scenarios"][0]
        self.assertEqual(again["recorded_with"]["record_format"], 3)       # not the version that re-judged it
        newer = copy.deepcopy(saved)
        newer["recorded_with"]["record_format"] = RECORD_FORMAT + 1
        self.assertIn("newer", recheck(s, a, newer).runs[0].reason)


if __name__ == "__main__":
    unittest.main()
