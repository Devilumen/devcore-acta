# Roadmap

Directions, not promises, and no dates. The order may change with feedback: say what you need in
[Ideas](https://github.com/Devilumen/devcore-acta/discussions/categories/ideas).

## Next

- **Auditing the logs of a deployed agent.** Today ACTA checks an agent that it runs itself. The goal is to read the
  records of an agent that is already running (tool calls and replies) and apply the same checks to them. What is
  missing from a log is not judged: missing data never gives a PASS.
- **Calibration on other models, with human labels.** The claim detector has been measured on 535 messages it had not
  seen ([`calibration`](https://github.com/Devilumen/devcore-acta/tree/main/calibration)), but one model wrote them all
  and another labelled them. Next: messages from other models, and a person's labels on a part of them.

## Later

- Claims in other languages (English only today).
- More demos: other industries and tools besides a web shop.
- Ready-made examples for popular local servers (Ollama, LM Studio, vLLM).

## Not planned

- An LLM judge: verdicts stay deterministic.
- Judging the tone or "helpfulness" of a reply.
