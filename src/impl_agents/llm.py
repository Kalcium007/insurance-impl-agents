"""Pluggable LLM clients: mock (offline), ollama, openai-compatible.

The mock client is extractive: it answers from retrieved context only.
That keeps unit tests and the demo honest — no invented facts — and is
itself a hallucination control, not a stand-in for a real model.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

import requests

from .config import (
    LLM_PROVIDER,
    OLLAMA_MODEL,
    OLLAMA_URL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
)


class LLMError(RuntimeError):
    pass


class BaseLLM(ABC):
    name = "base"

    @abstractmethod
    def complete(self, prompt: str, *, json_mode: bool = False) -> str:
        ...


class MockLLM(BaseLLM):
    """Offline extractive client.

    complete() expects the prompt to contain a section starting with
    `CONTEXT:`. Answers are sentences from that context that overlap the
    QUESTION. JSON mode returns a small plan/critique object.
    """

    name = "mock"

    def complete(self, prompt: str, *, json_mode: bool = False) -> str:
        question = ""
        qmatch = re.search(r"QUESTION:\s*(.+)", prompt)
        if qmatch:
            question = qmatch.group(1).strip()
        # CONTEXT is the last block in generate() prompts and contains
        # blank lines between hits. Non-greedy `.+?` up to `\n\n` truncated
        # after the first hit. Capture to end of prompt instead.
        ctx = ""
        cmatch = re.search(r"CONTEXT:\s*(.*)", prompt, re.DOTALL)
        if cmatch:
            ctx = cmatch.group(1).strip()

        if json_mode:
            # Used for plan / critique. Keep the graph deterministic offline.
            if "critique" in prompt.lower() or "citation" in prompt.lower():
                has_cite = bool(re.search(r"\[source:", ctx or prompt))
                return json.dumps(
                    {
                        "pass": has_cite,
                        "missing_citation": not has_cite,
                        "unsupported": False,
                        "reason": "mock: citation present" if has_cite else "mock: no [source:] tag",
                    }
                )
            return json.dumps(
                {
                    "tools": ["search_docs"],
                    "rewrite": None,
                    "reason": "mock: always retrieve first",
                }
            )

        if not ctx:
            return "I don't have enough context to answer. [source: none]"

        stop = {
            "what", "is", "the", "a", "an", "for", "of", "to", "in", "on",
            "and", "or", "how", "does", "do", "are", "which", "when", "with",
            "that", "this", "those", "these",
        }

        def stem(w: str) -> str:
            for suffix in ("ing", "ed", "es", "s"):
                if w.endswith(suffix) and len(w) > 4:
                    return w[: -len(suffix)]
            return w

        qwords = {
            stem(w)
            for w in re.findall(r"[a-z0-9]+", question.lower())
            if w not in stop
        }

        # One block per retrieved hit. Prefer earlier (higher-scored) hits;
        # never let a heading/citation echo outrank the body.
        blocks = re.split(r"\n{2,}(?=\[source:)", ctx)
        candidates: list[tuple[int, int, str]] = []  # rank, -overlap, sent
        for rank, block in enumerate(blocks):
            block = re.sub(r"([A-Za-z0-9,])\n([A-Za-z0-9])", r"\1 \2", block)
            sents = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", block)
                if s.strip()
            ]
            for i, sent in enumerate(sents):
                clean = re.sub(r"\[source:[^\]]+\]", "", sent).strip(" —-\t")
                if len(clean) < 25:
                    continue
                swords = {stem(w) for w in re.findall(r"[a-z0-9]+", clean.lower())}
                overlap = len(qwords & swords)
                if overlap >= 2:
                    candidates.append((rank, -overlap, sent))

        if not candidates:
            return (
                "I don't have enough context to answer that question. "
                "[source: none]"
            )

        candidates.sort(key=lambda x: (x[0], x[1]))
        best_rank, _, best = candidates[0]
        top = [best]
        # Keep list items that follow a "the following is true:" lead-in.
        if best.rstrip().endswith(":"):
            block = blocks[best_rank]
            block = re.sub(r"([A-Za-z0-9,])\n([A-Za-z0-9])", r"\1 \2", block)
            sents = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", block)
                if s.strip()
            ]
            if best in sents:
                i = sents.index(best)
                for nxt in sents[i + 1 : i + 5]:
                    clean = re.sub(r"\[source:[^\]]+\]", "", nxt).strip()
                    if len(clean) >= 15 and nxt not in top:
                        top.append(nxt)

        citem = re.search(r"\[source:\s*([^\]]+)\]", best) or re.search(
            r"\[source:\s*([^\]]+)\]", blocks[best_rank]
        )
        cite = f" [source: {citem.group(1).strip()}]" if citem else ""
        return " ".join(top) + cite


class OllamaLLM(BaseLLM):
    name = "ollama"

    def __init__(self, url: str = OLLAMA_URL, model: str = OLLAMA_MODEL) -> None:
        self.url = url.rstrip("/")
        self.model = model

    def complete(self, prompt: str, *, json_mode: bool = False) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            resp = requests.post(f"{self.url}/api/generate", json=payload, timeout=60)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"ollama request failed: {exc}") from exc
        return resp.json().get("response", "").strip()


class OpenAICompatLLM(BaseLLM):
    name = "openai_compat"

    def __init__(
        self,
        base_url: str = OPENAI_BASE_URL,
        api_key: str = OPENAI_API_KEY,
        model: str = OPENAI_MODEL,
    ) -> None:
        if not api_key:
            raise LLMError("OPENAI_API_KEY is empty")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def complete(self, prompt: str, *, json_mode: bool = False) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=60,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"openai_compat request failed: {exc}") from exc
        return resp.json()["choices"][0]["message"]["content"].strip()


def make_llm(provider: str | None = None) -> BaseLLM:
    provider = (provider or LLM_PROVIDER or "mock").lower()
    if provider == "mock":
        return MockLLM()
    if provider == "ollama":
        return OllamaLLM()
    if provider == "openai_compat":
        return OpenAICompatLLM()
    raise ValueError(f"unknown LLM_PROVIDER={provider}")
