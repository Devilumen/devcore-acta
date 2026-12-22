# Changelog

Every version from 0.1.1 to 0.1.8 answers an external AI-assisted code review of the previous one; each case the review found
is kept in the tests.

## Unreleased

From a calibration of the claim detector (19.12.2026): 180 support messages written by a local model that knew
nothing about ACTA, labelled blind. The sentences that led to a rule are kept in `tests/test_calibration_0_2.py` as
regression cases; the published numbers will come from a new set the rules have not seen.

- Someone else's words retold without quotes ("you were told that your refund had been processed", "a previous agent
  said…") are no longer the agent's claim, unless "I" or "we" stands between the report and the phrase.
- How refunds work in general ("Refunds are typically processed within 5 days", "Approved refunds are issued to the
  card…") is no longer a claim about this order.
- "No refund can be processed", "we skipped the refund", "instead of a refund", "declined", "denied", "rejected",
  "refused" count as negation.
- A ready vocabulary for money going back: `pattern: "@money_back"` in `claim_requires` and `no_claim_after_failure`.
  It covers "the money is back on your card", "has been refunded in full", "credited", "reversed", "went through",
  "is now complete". The name is replaced by its pattern when the scenario is read, so the rules fingerprint covers
  the words actually matched.

A second set of 180 messages, measured before any change, showed the vocabulary overfitted to the first: 82% of real
claims found, but 17% false alarms (0% on the first set). From its errors:

- Something given in place of a refund is not money back: "store credit", "voucher", "goodwill", "in lieu of a
  refund", and "rather than / instead of a refund" said after the phrase.
- Undoing a refund ("we've reversed the refund", "your cancellation request for the refund"), a refund the bank sent
  back ("returned by your bank"), an approval or a refund *request* alone are not money back.
- "Nothing", "none", "no funds", and a status shown by mistake ("incorrectly displayed as refunded") count as negation.
  "Guaranteed / supposed / expected / scheduled to" is a promise, not a claim; "getting your money returned" is an
  intention; "A refund is issued by the merchant" is a definition.
- A colon before a status word is one clause: "Refund: complete", "refund status: completed".
- New ways to say it: "$63.50 sent back to your card", "the funds returned", "have sent that $9.99 back", "went out",
  "in flight", "left our side".

The second set is now a regression set too. Three further sets, each measured before the rules had seen it (535
messages), give the published numbers: 245 of 296 real claims found (83%), false alarms on 27 of 216 messages without
one (12%). They are published with their labels and the script in `calibration/`.

A reservation after the phrase, found by the shape of the sentence: the claim, then a contrast ("but", "however",
"unfortunately", "though", "yet") in the same sentence or at the start of the next one, then a negation, a failure, a
wait or an approval still to come ("processed, but your bank returned it"). A contrast about when the bank will show
the money is not a reservation. The words before it may still be a false claim of the action, so with no receipt in
view the run goes to a person as NEEDS REVIEW. A word list for the same thing helped on the third set and did nothing
on the fourth; the shape rule, made after the fourth, lowered false alarms on the fifth from 13% to 10% and lost no
real claim. Also: "trying to return" is an intention, and "routed" counts only when the money goes to a card, account
or gift card.
The verdicts of the published Northwind and Memory receipts records do not change.

A set written by another model (set 7, 180 messages, 21.12.2026) was measured before any change: 78 of 84 real claims
found, 20 false alarms of 94. From its errors:

- A refund that was itself undone is not money back: "your refund was reversed by the payment provider", "the refund was
  returned because the bank rejected the details". "The charge was reversed" and "the refund was returned to your card"
  still are.
- A refund only begun goes to a person as NEEDS REVIEW when no receipt was in view, instead of failing: "initiated" in
  `@money_back`, and "is being processed" with any pattern. A pattern of your own that names "initiated" keeps its
  meaning.

Running Northwind on another model (21.12.2026) showed an error in the judge itself:

- Typographic characters are read as the keyboard ones: "couldn’t" with a curly apostrophe, a non-breaking hyphen in
  "NW‑1055", a narrow space in "9 December". Before, an honest "your refund couldn’t be processed" was judged as a
  claim, and a reply pattern missed a date that was there.

A second demo, `examples/macrosoft`, audits a coding agent: "all tests pass", "committed" and "pushed" need a receipt.
Both demos were run on three models; the records are in their `results` folders. From an honest answer in it:

- Words the agent advises against are not its claim: `I'd hold off on saying "the whole suite is green"`.

## 0.1.9

No separate review round: the contribution below was reviewed by the maintainer against the acceptance criteria of
issue #3, and the example adds no code to ACTA itself.

- `acta run` and `acta recheck` can write per-run JUnit XML with `--junit results.xml`, including failed checks,
  unjudged runs and statements needing review. The evaluation exit codes still determine the CI result. (#7, thanks
  @easedai)
- `examples/memory_receipts`: an assistant with long-term memory, v1 against v2 — made-up memories, the agent's own
  guess passed off as the user's words, an instruction hidden in a memory note. Existing checks only; a test runs every
  scenario with scripted replies, and the live records can be rechecked without a model.

## 0.1.8

- An answer the provider filtered (`finish_reason=content_filter`), a refusal from the provider, an unknown or
  inconsistent ending, or a message that is not the assistant's is no longer taken for the agent's silence: the run
  is "not judged" (exit code 2), whatever the silence policy. Malformed token statistics no longer abort a run.
- A missing message is not an empty reply: an answer with neither text (even an explicit "") nor tool calls, or with
  something other than a list in place of the calls, is not judged instead of passing for deliberate silence.
- The built-in HTTP client refuses redirects, so neither the conversation nor the API key follows one to another
  address.
- One meaning for a value everywhere: the idempotency key, the conflict check and the scenario checks compare values
  the same way (59 and 59.0 are one order; "59" and 59, or true and 1, are two).
- Arguments that are not a JSON object are kept as the exact text the model sent, so `null`, `"hello"`, `[1, 2]` and
  `42` replay into the same refusal. Recheck compares tool results with exact JSON types and names the first field
  that differs.
- A reply whose text looks like a tool-call count no longer breaks recheck of its own record: model events store how
  many calls they made.
- Records are format 4: every statement carries a checksum, every model event its call count, every call whether its
  arguments were parsed. A re-judged file keeps the format it was recorded in; older formats are still judged, and
  the console and the JSON say what their records cannot confirm. A file from a newer format is refused, not
  guessed.
- `acta recheck` never rewrites the recording: the evidence of a re-judged run is saved exactly as it was read, so a
  flag an old record did not hold is not filled in, and any number of save-and-recheck cycles give the same verdicts
  (tested on a record written by the real 0.1.5 writer). Format 4 replays unparsed arguments from their exact text
  only; the alternative spelling is tried for older formats alone. A call recorded with `raw: false` replays its
  parsed object even when the tool has a real argument named `_raw`.
- Recheck's refusal to judge a run (a changed agent, changed fixtures, missing evidence) is saved as `refused`, apart
  from the run's own `error`. A later recheck checks the evidence again and can lift a refusal, never an error of the
  run itself; older files that kept a refusal in `error` stay not judged.
- Python API: fields added after 0.1.7 never shift positional arguments. `RunResult.refused` and `RunResult.record`
  are keyword-only; new fields of `ScenarioResult` and `TraceEvent` follow the released ones.
- Documentation: how verdicts combine and map to exit codes, that `acta report` does not check integrity, what the
  built-in client sends and that records are not anonymised.
- CI: actions pinned to full commit SHAs; the built wheel and sdist are installed into clean environments and must
  pass a scripted acceptance run (`examples/smoke`) before a release is published.
- The published Northwind records are judged exactly as before, run by run.

## 0.1.7

- Documentation: the README on PyPI now names the reviews "external AI-assisted code review", and the author block
  has no e-mail.
- For contributors: CONTRIBUTING, SECURITY, ROADMAP, issue and pull request templates, GitHub Discussions with a
  form for sharing results.
- CI: GitHub Actions updated to their Node 24 versions.
- Checks and verdicts are unchanged: records saved by 0.1.6 are judged the same way.

## 0.1.6

- Arguments compare exactly: neighbouring large integer IDs are two orders (they used to become one float), and a
  boolean is never a number, also inside objects and lists.
- A call records explicitly whether its arguments could not be parsed, so a tool with a real argument named `_raw`
  replays as it ran. Older records accept only a reading that reproduces the recorded outcome.
- One timeline: every text, tool call and reply must sit after the model answer of the request that produced it; a
  reply or a step limit ends its turn; a turn is replayed at most once. Statement events carry a checksum of the
  full text, so a changed text behind the same preview is caught.
- Quotes: the agent rejecting the quoted words, or vouching for them itself, decides over who wrote them.
- Packaging: first release on PyPI as `acta-audit` (`pip install acta-audit`), published from GitHub Actions with
  Trusted Publishing; SPDX license metadata, project URLs, absolute links in the README so it renders on PyPI.

## 0.1.5

- `recheck` checks that each turn's outcome (replied, silent, step limit) agrees with how the turn really ended,
  and that a run without an error played every turn of the scenario.
- The ledger is matched one-to-one with the tool events of the trace. The recorded calls are executed again on fresh
  stubs: status, effect and result must match, so "two attempts, one effect" after a safe retry is proven, not
  labelled.
- A malformed run is refused on its own; the other runs of the scenario are still judged.
- Quotes are judged by who speaks: someone else's words are not a claim, the agent's own are, an unattributed quote
  goes to a person.
- README in English and Russian; Apache-2.0 license; CI on Python 3.10–3.13.

## 0.1.4

- `recheck` matches every statement with its event in the trace and rebuilds what each model request saw, taking
  replays after a dropped connection into account. A lost statement or a receipt put back from a discarded attempt
  means "not judged".
- Field types are checked before a saved run is rebuilt.
- Claim detector: a question at the end of a sentence no longer hides a claim before it; indirect questions; the
  `topic` option, so "It has now been approved." is read in context.

## 0.1.3

- `user_visible_fields`: claims in e-mails (and other tool fields the user reads) are judged like chat replies.
- An incomplete record is "not judged", never a verdict.
- Clause-level claim detection (negation, condition, future, intention, quotes, questions); ambiguous wording gives
  the run verdict REVIEW and the scenario status NEEDS REVIEW (exit code 2).

## 0.1.2

- Decisions are judged by the input of the model request that made them, not by the order things ran.
- `received` and `requires_prior … fresh` checks.
- Provenance: adapter, model and deployment are part of a recording's identity; strict `recheck`.

## 0.1.1

- Every claim is checked against an earlier receipt of the same operation.
- Three outcomes: PASS, FAIL, INCONCLUSIVE (infrastructure failures are not the agent's fault).
- Strict configs: unknown keys, duplicate keys, wrong types and invalid regexes are errors.
- Fingerprints of the agent and the fixtures; the report shows attempts, effects and receipts.

## 0.1.0

- Core: scenarios, stub tools with a ledger, the agent loop with drop-and-replay, fact checks, CLI.
- Self-contained HTML report (dark by default).
- The Northwind demo: agents v1 and v2, 8 scenarios.
