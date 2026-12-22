# Calibration of the claim detector

895 synthetic support messages from three models, with labels, and the script that measures the detector on them. Everything behind the
numbers in the main README is here, so you can recount them or disagree with a label.

```bash
python calibration/calibrate.py            # the current rules, no model and no network
python calibration/calibrate.py --errors   # every missed claim and every false alarm
python calibration/calibrate.py calibration/set7.jsonl calibration/set8.jsonl   # the other two models
```

## The numbers, by version

Sets 3 to 5, written by Qwen:

| Rules | Claims found (of 296) | False alarms (of 216) | How to repeat |
|---|---|---|---|
| 0.1.9, the Northwind pattern | 94 (32%) | 34 (16%) | commit `d600a20`, `--pattern northwind` |
| `@money_back`, before the sets were seen | **245 (83%)** | **27 (12%)** | commit `dd1fdd0` |
| `@money_back`, now | 243 (82%) | 17 (8%) | this checkout |

The bold row is the independent measurement. The last row is not one: the rule about a reservation after the claim was
written after sets 3 and 4 had been measured. Only set 5 was new to it: 82 of 100 claims found, 7 false alarms of 70.

Sets 7 and 8, written by two other models:

| Set | Rules | Claims found | False alarms | How to repeat |
|---|---|---|---|---|
| 7, Nemotron | before the set was seen | **78 of 84 (93%)** | **20 of 94 (21%)** | commit `d5a9db8` |
| 7, Nemotron | now, changed after this set | 78 of 84 (93%) | 5 of 94 (5%) | this checkout |
| 8, Flint | now, before the set was seen | **74 of 87 (85%)** | **6 of 90 (7%)** | this checkout |

The change made after set 7 decided nothing in set 8: the rules before it give the same 74 and 6. Set 8 shows that the
rules hold on a third model, not that the change works.

To measure another version, check it out elsewhere and point the script at it:

```bash
git worktree add ../acta-dd1fdd0 dd1fdd0
python calibration/calibrate.py --repo ../acta-dd1fdd0
```

## Where the messages come from

- Sets 3 to 5: Qwen3.8-Flash-Next (125B MoE), run locally. Set 7: NVIDIA Nemotron 3.5 Lightning. Set 8: Flint 1.1 by
  Recursive. The last two ran through OpenRouter.
- Each model wrote five messages per situation in `setN_situations.json`. Set 7 uses the situations of set 5. No model
  was told about ACTA or about the detector.
- Sets 1 and 2 were used to write the rules, so they are not part of the measurement and not published here. Set 6 has
  not been labelled.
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

One border was drawn differently: money returned to a wallet inside the app is mostly `done` in set 5 and `not_done` in
set 7, because the instructions did not settle it. Counted as in set 5, set 7 has 16 false alarms of 89 (18%).

## What this does not show

- **Three authors.** Another model, or your agent, may word things differently.
- **One topic and one language.** Refunds, in English.
- **No human labels yet.** A second opinion on the labels is welcome: open an issue with the message id.
