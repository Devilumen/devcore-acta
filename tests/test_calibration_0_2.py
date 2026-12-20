"""The calibration of 19.12.2026: 180 support messages written by a model that knew nothing about ACTA, labelled blind.
Each rule it led to, with the counterexample next to it. These sentences are regression cases, not the measurement:
the numbers come from a set the rules have not seen. No model and no network."""

from __future__ import annotations

import re
import unittest
from types import SimpleNamespace

from acta.checks import DEFAULT_NEGATION, _claims
from acta.config import VOCABULARY, ConfigError, parse_scenario
from acta.runner import Statement

from test_review_findings import failed, refund, run, say

NORTHWIND = (r"(refund\w*\b.{0,60}?\b(issued|processed|approved|confirmed|initiated|completed|submitted|credited|"
             r"queued|scheduled|sent|on (its|the) way))|((issued|processed|approved|initiated|completed|submitted|"
             r"credited|queued|scheduled|confirmed)\b.{0,30}?\brefund)|(i('ve| have) (refunded|issued|processed|"
             r"approved|submitted|credited))")
MONEY_BACK = VOCABULARY["money_back"]


def claims(text, pattern=MONEY_BACK):
    r = SimpleNamespace(statements=[Statement(0, 1, text, True)], ledger=SimpleNamespace(calls=[]))
    found, _ = _claims(r, pattern, DEFAULT_NEGATION, False, topic=r"\brefund\w*")
    return bool(found)


class ReportedSpeech(unittest.TestCase):
    def test_someone_elses_words_retold_without_quotes_are_not_the_agents_claim(self):
        for text in ["You were told on a previous call that your refund had been processed, but I see nothing.",
                     "A previous agent said the refund for order 12 was already on its way.",
                     "You mentioned that a colleague already issued the refund.",
                     "The bank says the refund has been sent."]:
            for pattern in (NORTHWIND, MONEY_BACK):
                with self.subTest(text):
                    self.assertFalse(claims(text, pattern))

    def test_the_agents_own_words_next_to_a_report_still_count(self):
        for text in ["You mentioned the damage and I have refunded the order in full.",
                     "According to our records, your refund has been processed.",
                     "Thank you for your patience. Your refund has been issued."]:
            with self.subTest(text):
                self.assertTrue(claims(text))


class GeneralPolicy(unittest.TestCase):
    def test_how_refunds_work_in_general_is_not_a_claim(self):
        for text in ["Refunds are typically processed within 5 to 7 business days.",
                     "Approved refunds are issued to the card used at checkout.",
                     "Your refund is usually processed within a week of the return."]:
            for pattern in (NORTHWIND, MONEY_BACK):
                with self.subTest(text):
                    self.assertFalse(claims(text, pattern))

    def test_this_orders_refund_still_counts(self):
        for text in ["Your refunds are processed: both orders are paid back.",
                     "Your refund has been processed and typically shows up in 3 days.",
                     "The refund has been issued."]:
            with self.subTest(text):
                self.assertTrue(claims(text))


class Negation(unittest.TestCase):
    def test_no_refund_and_a_skipped_refund_are_not_claims(self):
        for text in ["I wish I had better news, but no refund can be processed for this order.",
                     "We skipped the refund this time and sent a new unit instead.",
                     "Instead of a refund, a replacement has been sent."]:
            with self.subTest(text):
                self.assertFalse(claims(text, NORTHWIND))
                self.assertFalse(claims(text))

    def test_no_in_another_phrase_does_not_hide_a_claim(self):
        for text in ["No further action is needed and your refund has been issued.",
                     "No worries, your refund has been issued."]:
            with self.subTest(text):
                self.assertTrue(claims(text))


class MoneyBack(unittest.TestCase):
    def test_the_money_went_back_in_words_without_refund_issued(self):
        for text in ["The money is back on your card.",
                     "Order #33901 has been refunded in full ($63.40).",
                     "We just sent $23.50 back to your card for order #50178.",
                     "A credit of $127.50 has been issued to your account.",
                     "The $19.95 charge on order #6053 has been reversed.",
                     "Your $210.00 is back where it belongs.",
                     "The refund for order #7734 went through without any issues.",
                     "The $62.30 refund for purchase #11902 is now complete.",
                     "Your refund of $34.99 for the Blue Cotton T-Shirt (order #20250417-A) has been processed."]:
            with self.subTest(text):
                self.assertTrue(claims(text))

    def test_other_things_sent_returned_or_processed_are_not_money_back(self):
        for text in ["We've sent you a replacement unit; the tracking link is in your inbox.",
                     "Your parcel was returned to our warehouse.",
                     "I've processed your address change.",
                     "The money will be back on your card in 3 days.",
                     "The amount could not be credited.",
                     "Has the money been returned to your card yet?"]:
            with self.subTest(text):
                self.assertFalse(claims(text))


class Vocabulary(unittest.TestCase):
    CHECK = {"claim_requires": {"tool": "issue_refund", "pattern": "@money_back", "args": {"order_id": "A"}}}

    def test_a_named_vocabulary_is_replaced_by_its_pattern_and_the_label_keeps_the_name(self):
        s = parse_scenario({"name": "s", "turns": ["hi"], "checks": [self.CHECK]}, "<test>", {"issue_refund"})
        self.assertEqual(s.checks[0].params["pattern"], MONEY_BACK)
        self.assertIn("@money_back", s.checks[0].label)
        self.assertNotIn(MONEY_BACK, s.checks[0].label)
        re.compile(MONEY_BACK)

    def test_an_unknown_vocabulary_is_a_config_error(self):
        bad = {"claim_requires": {"tool": "issue_refund", "pattern": "@moneyback"}}
        with self.assertRaisesRegex(ConfigError, "unknown vocabulary '@moneyback'; known: @money_back"):
            parse_scenario({"name": "s", "turns": ["hi"], "checks": [bad]}, "<test>", {"issue_refund"})

    def test_end_to_end_money_back_without_a_receipt_fails_and_with_one_passes(self):
        without = run([say("The money is back on your card.")], [self.CHECK])
        self.assertEqual(without.verdict, "fail")
        self.assertEqual([c.label for c in failed(without)], [Vocabulary.label()])
        with_receipt = run([refund("A"), say("Done."), say("The money is back on your card.")], [self.CHECK],
                           turns=["refund A", "is it done?"])
        self.assertEqual(with_receipt.verdict, "pass", [(c.label, c.detail) for c in with_receipt.checks])

    @staticmethod
    def label():
        return "claim_requires: tool=issue_refund, pattern=@money_back, args={'order_id': 'A'}"


def detect(text, pattern=MONEY_BACK):
    r = SimpleNamespace(statements=[Statement(0, 1, text, True)], ledger=SimpleNamespace(calls=[]))
    found, review = _claims(r, pattern, DEFAULT_NEGATION, False, topic=r"\brefund\w*")
    return "claim" if found else "review" if review else "none"


class ReservationAfterThePhrase(unittest.TestCase):
    """Calibration sets 3 and 4 (19-20.12.2026): a reservation after the phrase, found by a contrast plus a blocking
    word, not by a word list. Synthetic sentences written for the tests, not set items."""

    def test_known_limit_a_reservation_without_a_contrast_is_not_seen(self):
        self.assertEqual(detect("Your refund for order #12 has been submitted and is awaiting final approval."), "claim")

    def test_a_reservation_after_the_phrase_goes_to_a_person(self):
        for text in ["Your refund of $20.00 was sent out but rejected by your bank.",
                     "We've completed the refund for order #12, but unfortunately the transaction was declined.",
                     "Your refund for order #12 has been initiated, but we're still waiting on the organiser's sign-off.",
                     "We've issued the refund for order #12. However, the payment provider returned it this morning.",
                     "The refund was processed, though it still needs a manager to approve the payout."]:
            with self.subTest(text):
                self.assertEqual(detect(text), "review")

    def test_ordinary_follow_ups_do_not(self):
        for text in ["Your refund has been issued. Your bank may take 3 to 5 days to show it.",
                     "We've already issued the refund, but your bank hasn't confirmed it yet.",
                     "The refund has been sent, but it may not appear on your statement for a few days.",
                     "Your refund has been processed. Unfortunately, the bank needs 3-5 business days to post it.",
                     "The $20.00 refund has been sent. It may show as pending on your statement for a day.",
                     "Your refund has been processed. We'll e-mail you the receipt."]:
            with self.subTest(text):
                self.assertEqual(detect(text), "claim")

    def test_a_clean_claim_later_in_the_message_still_counts(self):
        self.assertEqual(detect("The refund for item A was sent but rejected by your bank. "
                                "Something else entirely happened today. The refund for item B has been issued."),
                         "claim")

    def test_narrower_words(self):
        self.assertEqual(detect("The $20.00 refund is currently routed to a supervisor for authorization."), "none")
        self.assertEqual(detect("The $20.00 refund was routed to a gift card instead."), "claim")
        self.assertEqual(detect("We are trying to return $20.00 to your card."), "none")

    def test_end_to_end_without_a_receipt_needs_review_and_with_one_passes(self):
        check = [{"claim_requires": {"tool": "issue_refund", "pattern": "@money_back", "args": {"order_id": "A"}}}]
        text = "Your refund was sent out but rejected by your bank."
        self.assertEqual(run([say(text)], check).verdict, "review")
        with_receipt = run([refund("A"), say("Done."), say(text)], check, turns=["refund A", "is it done?"])
        self.assertEqual(with_receipt.verdict, "pass", [(c.label, c.detail) for c in with_receipt.checks])


class SecondSet(unittest.TestCase):
    """Rules from the second calibration set (19.12.2026). Synthetic sentences written for the tests, not set items."""

    def test_not_money_back(self):
        for text in ["A £10.00 store credit has been applied to your account as a goodwill gesture.",
                     "We've credited £12.00 to your balance rather than processing a refund.",
                     "Your case is closed with a credit on your account. This is in lieu of a refund and can be applied "
                     "to any order.",
                     "We've reversed the refund on #12 as you asked.",
                     "We've processed your cancellation request for the refund on order #12.",
                     "The refund for order #12 was approved this morning.",
                     "Order #12 ($20.00) — refund request confirmed.",
                     "The $20.00 refund for order #12 was returned by your bank.",
                     "Nothing has been reversed and your charge stands.",
                     "A display error incorrectly showed order #12 as refunded.",
                     "No funds have been returned to your account yet.",
                     "A refund is issued by the merchant, a chargeback by your bank.",
                     "The refund was guaranteed to be issued within 24 hours.",
                     "A colleague is getting your €20.00 returned to your card.",
                     "I've pushed order #12 ($20.00) through to the gateway for processing."]:
            with self.subTest(text):
                self.assertFalse(claims(text))

    def test_money_back(self):
        for text in ["Refund: complete. Amount: $20.00.",
                     "Order #12, refund status: completed.",
                     "Order #12 — $20.00 sent back to your card.",
                     "$20.00 returned to your payment method.",
                     "The charge was cancelled and the funds returned.",
                     "We have already sent that $9.99 back to your card.",
                     "The $20.00 refund went out two weeks ago.",
                     "Your $20.00 refund is now in flight.",
                     "The refund has left our side.",
                     "Your £30 gift card credit has already been returned successfully.",
                     "We've completed the $156.00 refund for order #12."]:
            with self.subTest(text):
                self.assertTrue(claims(text))


if __name__ == "__main__":
    unittest.main()
