"""LangGraph workflow: plan → retrieve → grade → generate → critique → review.

Branching: low retrieval score rewrites the query; exhausted retries or a
failed critique park the case for human review instead of guessing.
"""

from __future__ import annotations

import json
import logging
import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import MAX_RETRIES, RETRIEVAL_MIN_SCORE, RETRIEVAL_TOP_K
from .guardrails import check_draft
from .llm import BaseLLM
from .tools import ToolBox

logger = logging.getLogger("impl_agents.graph")


class AgentState(TypedDict):
    question: str
    plan: dict
    rewritten: str | None
    hits: list[dict]
    retries: int
    draft: str
    critique: dict
    needs_human: bool
    answer: str | None
    trace: Annotated[list[dict], operator.add]


def _trace(state: AgentState, node: str, **extra: Any) -> list[dict]:
    event = {"node": node, "retries": state.get("retries", 0), **extra}
    logger.info("trace %s", event)
    return [event]


def _context_block(hits: list[dict]) -> str:
    if not hits:
        return "(no retrieved chunks)"
    # h["text"] already starts with the heading. Do not repeat it — the
    # extra heading tokens used to outrank the actual body in the mock.
    return "\n\n".join(f"{h['citation']}\n{h['text']}" for h in hits)


class InsuranceAgent:
    def __init__(self, llm: BaseLLM, tools: ToolBox) -> None:
        self.llm = llm
        self.tools = tools
        self.graph = self._build()

    # ---- nodes -------------------------------------------------------

    def plan(self, state: AgentState) -> dict:
        prompt = (
            "You are planning tool calls for an insurance implementation QA agent.\n"
            "Available tools: search_docs, get_product, get_riders, calc_premium.\n"
            f"QUESTION: {state['question']}\n"
            "Return JSON: {\"tools\": [\"search_docs\"], \"reason\": \"...\"}\n"
            "Always include search_docs unless the question is only a premium calculation.\n"
        )
        raw = self.llm.complete(prompt, json_mode=True)
        try:
            plan = json.loads(raw)
        except json.JSONDecodeError:
            plan = {"tools": ["search_docs"], "reason": "fallback: bad planner JSON"}
        return {"plan": plan, "trace": _trace(state, "plan", plan=plan)}

    def retrieve(self, state: AgentState) -> dict:
        query = state.get("rewritten") or state["question"]
        hits = self.tools.call("search_docs", {"query": query, "k": RETRIEVAL_TOP_K})
        return {
            "hits": hits,
            "trace": _trace(
                state,
                "retrieve",
                query=query,
                top=float(hits[0]["score"]) if hits else 0.0,
                n=len(hits),
            ),
        }

    def grade(self, state: AgentState) -> dict:
        top = float(state["hits"][0]["score"]) if state["hits"] else 0.0
        ok = bool(state["hits"]) and top >= RETRIEVAL_MIN_SCORE
        return {
            "trace": _trace(state, "grade", top=top, ok=ok, threshold=RETRIEVAL_MIN_SCORE)
        }

    def rewrite(self, state: AgentState) -> dict:
        # Deterministic rewrite: strip filler, keep product codes / nouns.
        q = state["question"]
        for filler in ("please", "kindly", "can you tell me", "i want to know"):
            q = q.replace(filler, "")
        q = " ".join(q.split())
        return {
            "rewritten": q or state["question"],
            "retries": state.get("retries", 0) + 1,
            "trace": _trace(state, "rewrite", rewritten=q),
        }

    def generate(self, state: AgentState) -> dict:
        prompt = (
            "You are an insurance implementation assistant. Answer ONLY from CONTEXT.\n"
            "Rules:\n"
            "1. End with a citation tag copied from CONTEXT, e.g. [source: aegis_motor.md#Waiting periods]\n"
            "2. If CONTEXT is insufficient, reply exactly: I don't have enough context to answer. [source: none]\n"
            "3. Never invent waiting periods, premiums, or product codes.\n\n"
            f"QUESTION: {state.get('rewritten') or state['question']}\n\n"
            f"CONTEXT:\n{_context_block(state['hits'])}\n"
        )
        draft = self.llm.complete(prompt, json_mode=False)
        return {"draft": draft, "trace": _trace(state, "generate", chars=len(draft))}

    def critique(self, state: AgentState) -> dict:
        result = check_draft(state["draft"], state["hits"], RETRIEVAL_MIN_SCORE)
        return {
            "critique": {
                "passed": result.passed,
                "reasons": result.reasons,
                "missing_citation": result.missing_citation,
                "unsupported": result.unsupported,
                "overconfident": result.overconfident,
            },
            "trace": _trace(state, "critique", passed=result.passed, reasons=result.reasons),
        }

    def human_review(self, state: AgentState) -> dict:
        # In production this writes to a review queue. Here we park the
        # draft with the failure reasons so an operator can decide.
        return {
            "needs_human": True,
            "answer": None,
            "trace": _trace(
                state,
                "human_review",
                reasons=state.get("critique", {}).get("reasons", []),
                draft_chars=len(state.get("draft") or ""),
            ),
        }

    # ---- routing -----------------------------------------------------

    def after_grade(self, state: AgentState) -> str:
        top = float(state["hits"][0]["score"]) if state["hits"] else 0.0
        if state["hits"] and top >= RETRIEVAL_MIN_SCORE:
            return "generate"
        if state.get("retries", 0) < MAX_RETRIES:
            return "rewrite"
        return "human_review"

    def after_critique(self, state: AgentState) -> str:
        if state.get("critique", {}).get("passed"):
            return "done"
        if state.get("retries", 0) < MAX_RETRIES:
            return "rewrite"
        return "human_review"

    # ---- assembly ----------------------------------------------------

    def _build(self):
        builder = StateGraph(AgentState)
        builder.add_node("plan", self.plan)
        builder.add_node("retrieve", self.retrieve)
        builder.add_node("grade", self.grade)
        builder.add_node("rewrite", self.rewrite)
        builder.add_node("generate", self.generate)
        builder.add_node("critique", self.critique)
        builder.add_node("human_review", self.human_review)

        builder.add_edge(START, "plan")
        builder.add_edge("plan", "retrieve")
        builder.add_edge("retrieve", "grade")
        builder.add_conditional_edges(
            "grade",
            self.after_grade,
            {"generate": "generate", "rewrite": "rewrite", "human_review": "human_review"},
        )
        builder.add_edge("rewrite", "retrieve")
        builder.add_edge("generate", "critique")
        builder.add_conditional_edges(
            "critique",
            self.after_critique,
            {"done": END, "rewrite": "rewrite", "human_review": "human_review"},
        )
        builder.add_edge("human_review", END)
        return builder.compile()

    def invoke(self, question: str) -> dict:
        initial: AgentState = {
            "question": question,
            "plan": {},
            "rewritten": None,
            "hits": [],
            "retries": 0,
            "draft": "",
            "critique": {},
            "needs_human": False,
            "answer": None,
            "trace": [],
        }
        final = self.graph.invoke(initial)
        if final.get("needs_human"):
            return final
        final["answer"] = final.get("draft")
        return final
