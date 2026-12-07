"""Eval harness: retrieval hit + citation + keyword recall.

questions.jsonl rows:
  {"question": "...", "expect_keywords": ["48 hours"], "expect_source": "aegis_motor.md"}
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import EVAL_PATH
from .graph import InsuranceAgent


@dataclass
class CaseResult:
    question: str
    status: str  # ok | needs_human
    answer: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    top_source: str | None = None
    top_score: float = 0.0


def load_cases(path: Path = EVAL_PATH) -> list[dict]:
    cases: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            cases.append(json.loads(line))
    return cases


def run_case(agent: InsuranceAgent, case: dict) -> CaseResult:
    question = case["question"]
    result = agent.invoke(question)
    answer = result.get("answer") or result.get("draft") or ""
    status = "needs_human" if result.get("needs_human") else "ok"
    failures: list[str] = []

    if status == "needs_human":
        # Parking an unsupported question for a human is a correct refusal path.
        if case.get("must_refuse"):
            return CaseResult(
                question=question,
                status=status,
                answer=answer,
                passed=True,
                failures=[],
            )
        failures.append("parked for human review")
    else:
        hits = result.get("hits") or []
        if hits:
            top_source = hits[0]["source"]
            top_score = float(hits[0]["score"])
        else:
            top_source, top_score = None, 0.0

        expect_src = case.get("expect_source")
        if expect_src:
            allowed = expect_src if isinstance(expect_src, list) else [expect_src]
            cited = re.search(r"\[source:\s*([^\]]+)\]", answer)
            cited_src = cited.group(1) if cited else ""
            sources_to_check = [cited_src, top_source or ""]
            if not any(s in src for s in allowed for src in sources_to_check):
                failures.append(
                    f"expected source {allowed}, got cited={cited_src!r} top={top_source!r}"
                )

        for kw in case.get("expect_keywords", []):
            if kw.lower() not in answer.lower():
                failures.append(f"missing keyword: {kw}")

        if case.get("require_citation", True) and "[source:" not in answer.lower():
            failures.append("answer missing [source:] tag")

        if case.get("must_refuse") and "don't have enough context" not in answer.lower():
            failures.append("expected a refusal")

        if not case.get("must_refuse") and "don't have enough context" in answer.lower():
            failures.append("unexpected refusal")

        return CaseResult(
            question=question,
            status=status,
            answer=answer,
            passed=not failures,
            failures=failures,
            top_source=top_source,
            top_score=top_score,
        )

    return CaseResult(
        question=question,
        status=status,
        answer=answer,
        passed=False,
        failures=failures,
    )


def run_all(agent: InsuranceAgent, path: Path = EVAL_PATH) -> dict:
    cases = load_cases(path)
    results = [run_case(agent, c) for c in cases]
    passed = sum(1 for r in results if r.passed)
    return {
        "passed": passed,
        "total": len(results),
        "pass_rate": round(passed / len(results), 3) if results else 0.0,
        "results": results,
    }


def print_report(report: dict) -> None:
    print(f"PASS {report['passed']}/{report['total']} ({report['pass_rate']:.0%})")
    for r in report["results"]:
        mark = "PASS" if r.passed else "FAIL"
        print(f"  [{mark}] {r.question[:90]}")
        if not r.passed:
            for f in r.failures:
                print(f"      - {f}")
            print(f"      answer: {r.answer[:200]!r}")
