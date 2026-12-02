# ACTA — AI Agent Audit Framework

*Audit actions. Not answers.* — *Acta, non verba.*

Deterministic evaluation and operational reliability for AI agents.

> Work in progress. The full README comes after the demo.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
PYTHONPATH=src python3 -m acta.cli run --agent agent.yaml --scenarios scenarios/ --repeat 3 --json results.json
```
