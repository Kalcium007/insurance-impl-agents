"""Tool registry with JSON-schema descriptions (MCP-style, in-process).

The agent never writes SQL. It calls typed tools; this module is the only
place that touches SQLite or the TF-IDF index.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable

from .store import TfidfStore, calc_premium, get_product, get_riders


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # JSON schema
    fn: Callable[..., Any]


def _search_docs(query: str, k: int = 4, _store: TfidfStore | None = None) -> list[dict]:
    if _store is None:
        raise RuntimeError("search_docs requires a fitted TfidfStore")
    return _store.search(query, k=k)


def _get_product(product_code: str) -> dict | None:
    return get_product(product_code)


def _get_riders(product_code: str) -> list[dict]:
    return get_riders(product_code)


def _calc_premium(
    product_code: str, idv: float, ncb_years: int = 1, riders: list[str] | None = None
) -> dict:
    return calc_premium(product_code, idv=idv, ncb_years=ncb_years, riders=riders)


def default_tools(store: TfidfStore | None = None) -> list[Tool]:
    """Bind the store at construction so tools stay serialisable in schemas."""
    search_fn = (
        (lambda query, k=4: _search_docs(query, k=k, _store=store))
        if store is not None
        else _search_docs
    )
    return [
        Tool(
            name="search_docs",
            description="Search policy, claims, and SOP markdown. Returns chunks with scores and [source:] tags.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer", "minimum": 1, "maximum": 8, "default": 4},
                },
                "required": ["query"],
            },
            fn=search_fn,
        ),
        Tool(
            name="get_product",
            description="Look up one product's configuration row by product_code.",
            parameters={
                "type": "object",
                "properties": {"product_code": {"type": "string"}},
                "required": ["product_code"],
            },
            fn=_get_product,
        ),
        Tool(
            name="get_riders",
            description="List optional riders and extra premium for a motor product.",
            parameters={
                "type": "object",
                "properties": {"product_code": {"type": "string"}},
                "required": ["product_code"],
            },
            fn=_get_riders,
        ),
        Tool(
            name="calc_premium",
            description="Deterministic motor premium from IDV, NCB years, and rider codes. Never guess premiums in prose — call this.",
            parameters={
                "type": "object",
                "properties": {
                    "product_code": {"type": "string"},
                    "idv": {"type": "number"},
                    "ncb_years": {"type": "integer", "minimum": 1, "maximum": 5, "default": 1},
                    "riders": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["product_code", "idv"],
            },
            fn=_calc_premium,
        ),
    ]


class ToolBox:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool {name}; available={self.names()}")
        return self._tools[name]

    def call(self, name: str, args: dict | None = None) -> Any:
        tool = self.get(name)
        args = args or {}
        sig = inspect.signature(tool.fn)
        filtered = {k: v for k, v in args.items() if k in sig.parameters}
        return tool.fn(**filtered)

    def openai_specs(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._tools.values()
        ]
