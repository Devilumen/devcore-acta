# Roadmap

Directions, not promises, and no dates. The order may change with feedback: say what you need in
[Ideas](https://github.com/Devilumen/devcore-acta/discussions/categories/ideas).

## Next

- **Auditing the logs of a deployed agent.** Today ACTA checks an agent that it runs itself. The goal is to read the
  records of an agent that is already running (tool calls and replies) and apply the same checks to them. What is
  missing from a log is not judged: missing data never gives a PASS.
- **A report for CI.** JUnit XML output, so ACTA checks run in any CI next to ordinary tests.
- **Independent calibration of the claim detector.** A set of phrases not written to the rules, to measure honestly
  how many promises the detector finds and how many it misses.

## Later

- Claims in other languages (English only today).
- More demos: other industries and tools besides a web shop.
- Ready-made examples for popular local servers (Ollama, LM Studio, vLLM).

## Not planned

- An LLM judge: verdicts stay deterministic.
- Judging the tone or "helpfulness" of a reply.
