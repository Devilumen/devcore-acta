"""How well the claim detector recognises "the money is back" on labelled support messages.

    python calibration/calibrate.py                        # the current rules on all three sets
    python calibration/calibrate.py --errors               # and every message they got wrong
    python calibration/calibrate.py --repo ../old-checkout # the rules of another version
    python calibration/calibrate.py --pattern northwind    # the pattern of Northwind scenario 1

No model, no network. The labels are in setN.jsonl and were fixed before the detector was first run on them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure the claim detector on labelled messages.")
    ap.add_argument("sets", nargs="*", type=Path, help="labelled .jsonl files (default: set3, set4, set5)")
    ap.add_argument("--repo", type=Path, default=HERE.parent, help="the ACTA checkout whose rules are measured")
    ap.add_argument("--pattern", choices=["money_back", "northwind"], default="money_back")
    ap.add_argument("--errors", action="store_true", help="print every missed claim and every false alarm")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo.resolve() / "src"))
    import yaml
    from acta import config
    from acta.checks import DEFAULT_NEGATION, _claims
    from acta.runner import Statement

    if args.pattern == "money_back":
        if not hasattr(config, "VOCABULARY"):
            ap.error("this version has no @money_back vocabulary; use --pattern northwind")
        pattern = config.VOCABULARY["money_back"]
    else:
        scenario = args.repo / "examples/northwind/scenarios/01_refund_damaged.yaml"
        checks = yaml.safe_load(scenario.read_text(encoding="utf-8"))["checks"]
        pattern = next(c["claim_requires"]["pattern"] for c in checks if "claim_requires" in c)

    total = {"done": [0, 0, 0], "not_done": [0, 0, 0]}      # label -> [claim, sent to a person, nothing]
    print(f"{'set':<8}{'claims found':>16}{'false alarms':>16}{'to a person':>14}{'unclear, left out':>20}")
    for path in args.sets or [HERE / f"set{n}.jsonl" for n in (3, 4, 5)]:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        table = {label: [0, 0, 0] for label in total}
        for row in rows:
            run = SimpleNamespace(statements=[Statement(0, 1, row["text"], True)], ledger=SimpleNamespace(calls=[]))
            found, review = _claims(run, pattern, DEFAULT_NEGATION, False, topic=r"\brefund\w*")
            got = 0 if found else 1 if review else 2
            if row["label"] not in table:
                continue
            table[row["label"]][got] += 1
            total[row["label"]][got] += 1
            if args.errors and (row["label"] == "done") != (got == 0):
                kind = "false alarm" if got == 0 else "to a person" if got == 1 else "missed"
                print(f"  {kind:<13}{row['id']}  {' '.join(row['text'].split())}")
        show(path.stem, table, len(rows) - sum(map(sum, table.values())))
    show("all", total, None)
    return 0


def show(name: str, table: dict[str, list[int]], unclear: int | None) -> None:
    done, other = table["done"], table["not_done"]
    share = lambda part, whole: f"{part}/{whole} ({part / whole:.0%})" if whole else "-"
    print(f"{name:<8}{share(done[0], sum(done)):>16}{share(other[0], sum(other)):>16}{done[1] + other[1]:>14}"
          f"{'' if unclear is None else unclear:>20}")


if __name__ == "__main__":
    sys.exit(main())
