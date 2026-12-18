"""JUnit XML for CI. Use the runner's verdicts, including its distinction between failure and not judged."""

from __future__ import annotations

import re
from xml.etree import ElementTree as ET

from .runner import ScenarioResult


def render_junit(results: list[ScenarioResult], input_error: str = "") -> str:
    suite = ET.Element("testsuite", name="ACTA")

    def error_case(scenario: str, name: str, reason: str) -> None:
        case = ET.SubElement(suite, "testcase", classname=scenario, name=name)
        ET.SubElement(case, "error", message=reason).text = reason

    if input_error:
        error_case("ACTA", "evaluation input", input_error)
    for result in results:
        name = result.scenario.name
        if not result.runs:
            error_case(name, "no runs", "No runs recorded for this scenario")
        for index, run in enumerate(result.runs, 1):
            case = ET.SubElement(suite, "testcase", classname=name, name=f"run {index}",
                                 time=f"{run.total_ms / 1000:.6f}")
            if run.verdict == "error":
                ET.SubElement(case, "error", message=run.reason).text = run.reason
            elif run.verdict == "fail":
                failed = [c for c in run.checks if not c.passed]
                ET.SubElement(case, "failure", message=failed[0].label).text = "\n".join(
                    f"{c.label}: {c.detail}" for c in failed)
            elif run.verdict == "review":
                reason = "\n".join(f"{c.label}: {c.review}" for c in run.checks if c.review)
                ET.SubElement(case, "skipped", message=reason).text = reason

    suite.set("tests", str(len(suite)))
    for attr, tag in (("failures", "failure"), ("errors", "error"), ("skipped", "skipped")):
        suite.set(attr, str(len(suite.findall(f"testcase/{tag}"))))
    ET.indent(suite)
    # Agent text and error messages can contain characters (e.g. NUL) forbidden by XML 1.0.
    return re.sub(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "\ufffd",
                  ET.tostring(suite, encoding="unicode")) + "\n"
