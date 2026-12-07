"""Flask API: POST /ask, GET /health, GET /reviews, POST /reviews/<id>/resolve."""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field

from flask import Flask, jsonify, request

from .config import RETRIEVAL_MIN_SCORE, RETRIEVAL_TOP_K
from .graph import InsuranceAgent
from .llm import make_llm
from .store import TfidfStore
from .tools import ToolBox, default_tools

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


@dataclass
class ReviewItem:
    id: str
    question: str
    draft: str
    reasons: list[str]
    trace: list[dict] = field(default_factory=list)
    resolved: bool = False
    final_answer: str | None = None


def create_app(
    agent: InsuranceAgent | None = None,
    store: TfidfStore | None = None,
) -> Flask:
    app = Flask("insurance-impl-agents")
    if store is None:
        store = TfidfStore.load()
    if agent is None:
        agent = InsuranceAgent(make_llm(), ToolBox(default_tools(store)))

    reviews: list[ReviewItem] = []
    lock = threading.Lock()

    @app.get("/health")
    def health():
        return jsonify(
            {
                "ok": True,
                "llm": agent.llm.name,
                "tools": agent.tools.names(),
                "chunks": len(store.chunks),
                "retrieval_min_score": RETRIEVAL_MIN_SCORE,
            }
        )

    @app.post("/ask")
    def ask():
        body = request.get_json(silent=True) or {}
        question = (body.get("question") or "").strip()
        if not question:
            return jsonify({"error": "question is required"}), 400
        result = agent.invoke(question)
        if result.get("needs_human"):
            item = ReviewItem(
                id=uuid.uuid4().hex[:12],
                question=question,
                draft=result.get("draft") or "",
                reasons=result.get("critique", {}).get("reasons", []),
                trace=result.get("trace", []),
            )
            with lock:
                reviews.append(item)
            return (
                jsonify(
                    {
                        "status": "needs_human",
                        "review_id": item.id,
                        "reasons": item.reasons,
                        "draft": item.draft,
                        "trace": item.trace,
                    }
                ),
                202,
            )
        return jsonify(
            {
                "status": "ok",
                "answer": result.get("answer"),
                "hits": [
                    {k: h[k] for k in ("source", "heading", "score", "citation")}
                    for h in result.get("hits", [])
                ],
                "trace": result.get("trace", []),
            }
        )

    @app.get("/reviews")
    def list_reviews():
        with lock:
            return jsonify(
                [
                    {
                        "id": r.id,
                        "question": r.question,
                        "draft": r.draft,
                        "reasons": r.reasons,
                        "resolved": r.resolved,
                    }
                    for r in reviews
                    if not r.resolved
                ]
            )

    @app.post("/reviews/<review_id>/resolve")
    def resolve(review_id: str):
        body = request.get_json(silent=True) or {}
        answer = (body.get("answer") or "").strip()
        if not answer:
            return jsonify({"error": "answer is required"}), 400
        with lock:
            for r in reviews:
                if r.id == review_id and not r.resolved:
                    r.resolved = True
                    r.final_answer = answer
                    return jsonify({"status": "resolved", "id": r.id, "answer": answer})
        return jsonify({"error": "review not found"}), 404

    return app
