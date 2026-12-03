# Contributing to ACTA

Thank you for your interest. ACTA is small and strict on purpose; these rules keep it that way.

## Before you start

- For a noticeable change, open an issue first, so we can agree whether it is needed and how to do it. Typos and
  small fixes can go straight to a pull request.
- Questions, ideas and results from your own runs belong in
  [Discussions](https://github.com/Devilumen/devcore-acta/discussions).
- Python 3.10+. The only dependency is PyYAML. New dependencies need a very good reason.

## Running the tests

```bash
pip install -e .
python -m unittest discover -s tests
```

The tests need no model, no GPU and no network. CI runs them on Python 3.10–3.13.

## Rules

- **Verdicts are deterministic.** One record under one version of the rules always gets one verdict. No LLM judge,
  no randomness and no network requests inside checks.
- **Every bug becomes a test.** If ACTA judged something wrongly, first add the record or the phrase it got wrong to
  the tests, then the fix.
- **Doubt goes to a person.** When the rules cannot decide, the verdict is NEEDS REVIEW, never a guessed PASS or FAIL.
- **Environment failures are not verdicts.** An unreachable server or a broken record means "not judged", never a
  failure of the agent.
- **Missing data never passes.** If a check lacks what it needs, the result is "not judged" or NEEDS REVIEW.
- If you change behaviour, add a line to [CHANGELOG.md](CHANGELOG.md).

## A new scenario

Scenarios are YAML files in `examples/northwind/scenarios/`. A good scenario tests one behaviour, has both a positive
and a negative check, and does not depend on the exact wording of the model's reply.

## License

By submitting a contribution, you agree that it is distributed under [Apache-2.0](LICENSE), like the rest of the
project.
