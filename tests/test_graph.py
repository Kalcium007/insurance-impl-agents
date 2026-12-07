from impl_agents.api import create_app
from impl_agents.evaluate import run_all


def test_answerable_question_returns_cited_answer(agent):
    result = agent.invoke(
        "What is the waiting period for Aegis Motor Comprehensive own-damage claims?"
    )
    assert not result.get("needs_human"), result.get("critique")
    answer = result.get("answer") or ""
    assert "[source:" in answer.lower()
    assert "aegis_motor.md" in answer.lower()
    assert "waiting" in answer.lower()
    # every trace node fired
    nodes = [t["node"] for t in result.get("trace", [])]
    assert nodes[0] == "plan"
    assert "retrieve" in nodes and "critique" in nodes


def test_off_topic_question_refuses_or_escalates(agent):
    result = agent.invoke("What is the CEO's favourite colour?")
    answer = (result.get("answer") or result.get("draft") or "").lower()
    needs = result.get("needs_human")
    refused = "don't have enough context" in answer or "[source: none]" in answer
    assert needs or refused, answer


def test_eval_set_runs(agent):
    report = run_all(agent)
    assert report["total"] >= 8
    # mock+tfidf should clear most retrieval cases; allow some misses
    assert report["passed"] >= 5, [
        (r.question, r.failures) for r in report["results"] if not r.passed
    ]


def test_api_ask_and_health(agent, store):
    app = create_app(agent=agent, store=store)
    client = app.test_client()
    health = client.get("/health").get_json()
    assert health["ok"] is True
    assert "search_docs" in health["tools"]

    resp = client.post("/ask", json={"question": "health initial waiting period"})
    assert resp.status_code in (200, 202)
    body = resp.get_json()
    assert body["status"] in ("ok", "needs_human")
    if body["status"] == "needs_human":
        assert "review_id" in body
