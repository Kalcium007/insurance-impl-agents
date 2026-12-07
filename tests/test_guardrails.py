from impl_agents.guardrails import check_draft, extract_citations


HITS = [
    {"source": "aegis_motor.md", "score": 0.42, "text": "no waiting period"},
    {"source": "claims_sop.md", "score": 0.21, "text": "FIR above 50000"},
]


def test_pass_with_valid_citation():
    draft = "Own-damage claims have no waiting period. [source: aegis_motor.md]"
    c = check_draft(draft, HITS, min_score=0.08)
    assert c.passed, c.reasons
    assert extract_citations(draft) == ["aegis_motor.md"]


def test_fail_without_citation():
    c = check_draft("Own-damage has no waiting period.", HITS, min_score=0.08)
    assert not c.passed
    assert c.missing_citation


def test_fail_on_invented_source():
    draft = "Something. [source: made_up.md]"
    c = check_draft(draft, HITS, min_score=0.08)
    assert not c.passed


def test_refuse_when_retrieval_empty_or_low():
    c = check_draft("Any answer [source: aegis_motor.md]", [], min_score=0.08)
    assert not c.passed and c.unsupported
    c2 = check_draft(
        "Any answer [source: aegis_motor.md]",
        [{"source": "aegis_motor.md", "score": 0.01, "text": "x"}],
        min_score=0.08,
    )
    assert not c2.passed and c2.unsupported


def test_fail_on_overconfidence():
    draft = "Claims are always cashless. [source: claims_sop.md]"
    c = check_draft(draft, HITS, min_score=0.08)
    assert not c.passed and c.overconfident
