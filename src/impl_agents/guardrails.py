"""Guardrails: citations, refusals, overconfidence, retry budget.

A draft passes only if it cites at least one retrieved source and does
not invent a confident answer when retrieval was empty / below threshold.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CITE_RE = re.compile(r"\[source:\s*([^\]]+)\]")
OVERCONFIDENT = (
    "always", "never", "definitely", "guaranteed", "without doubt",
    "obviously", "certainly", "100% safe", "no risk",
)


@dataclass
class Critique:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    missing_citation: bool = False
    unsupported: bool = False
    overconfident: bool = False


def extract_citations(text: str) -> list[str]:
    return [c.strip() for c in CITE_RE.findall(text or "")]


def check_draft(
    draft: str,
    hits: list[dict],
    min_score: float,
    *,
    require_citation: bool = True,
) -> Critique:
    reasons: list[str] = []
    citations = extract_citations(draft)
    valid_sources = {h["source"] for h in hits}
    top_score = max((h["score"] for h in hits), default=0.0)

    if not hits or top_score < min_score:
        return Critique(
            passed=False,
            reasons=[
                f"retrieval below threshold (top={top_score:.3f} < {min_score:.3f}); refuse rather than guess"
            ],
            unsupported=True,
        )

    if require_citation and not citations:
        return Critique(
            passed=False,
            reasons=["draft has no [source: file] citation"],
            missing_citation=True,
        )

    if require_citation:
        unknown = [c for c in citations if not any(c.startswith(s) or s in c for s in valid_sources)]
        if unknown:
            reasons.append(
                f"citations not in retrieved set: {unknown}; allowed={sorted(valid_sources)}"
            )
            return Critique(
                passed=False,
                reasons=reasons,
                missing_citation=True,
            )

    lower = (draft or "").lower()
    overconfident_words = [w for w in OVERCONFIDENT if w in lower]
    if overconfident_words:
        reasons.append(f"overconfident wording: {overconfident_words}")
        return Critique(
            passed=False,
            reasons=reasons,
            overconfident=True,
        )

    return Critique(passed=True, reasons=["ok"])
