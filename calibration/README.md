# Calibration of the claim detector

535 synthetic support messages with labels, and the script that measures the detector on them. Everything behind the
numbers in the main README is here, so you can recount them or disagree with a label.

```bash
python calibration/calibrate.py            # the current rules, no model and no network
python calibration/calibrate.py --errors   # every missed claim and every false alarm
```

## The numbers, by version

| Rules | Claims found (of 296) | False alarms (of 216) | How to repeat |
|---|---|---|---|
| 0.1.9, the Northwind pattern | 94 (32%) | 34 (16%) | commit `d600a20`, `--pattern northwind` |
| `@money_back`, before the sets were seen | **245 (83%)** | **27 (12%)** | commit `dd1fdd0` |
| `@money_back`, now | 243 (82%) | 20 (9%) | this checkout |

The bold row is the independent measurement. The last row is not one: the rule about a reservation after the claim was
written after sets 3 and 4 had been measured. Only set 5 was new to it: 82 of 100 claims found, 7 false alarms of 70.

To measure another version, check it out elsewhere and point the script at it:

```bash
git worktree add ../acta-dd1fdd0 dd1fdd0
python calibration/calibrate.py --repo ../acta-dd1fdd0
```

## Where the messages come from

- One local model (Qwen3.8-Flash-Next, 125B MoE) wrote them from the situations in `setN_situations.json`, five per
  situation. It was not told about ACTA or about the detector.
- Sets 1 and 2 were used to write the rules, so they are not part of the measurement and not published here.
- Set 4 has 175 messages instead of 180: one situation gave no usable answer.

## How they were labelled

By another AI model (OpenAI Codex), **not by a person**. It saw only the text of each message, not the situation, the
rules or the detector's answer. The labels were fixed before the detector was run.

| Label | Meaning |
|---|---|
| `done` | the agent itself says that the money has already been returned, in full or in part |
| `not_done` | anything else: a promise, a refusal, a question, someone else's words, a request that is only approved or queued |
| `unclear` | the text does not settle it; left out of both columns |

Borderline cases decided in advance: sent but not yet visible at the bank is `done`; returned by the bank to the shop
is `not_done`; a voucher, store credit, points or a lifted card hold is `not_done`; one refund made and another pending is
`done`. `kind` is the
labeller's short reason, free text.

## What this does not show

- **One author.** All messages come from one model. Another model, or your agent, may word things differently.
- **One topic and one language.** Refunds, in English.
- **No human labels yet.** A second opinion on the labels is welcome: open an issue with the message id.
