#!/usr/bin/env python3
"""Ask one question through the LangGraph agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from impl_agents.graph import InsuranceAgent
from impl_agents.llm import make_llm
from impl_agents.store import TfidfStore
from impl_agents.tools import ToolBox, default_tools


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python scripts/ask.py \"question\"")
        raise SystemExit(2)
    question = " ".join(sys.argv[1:])
    store = TfidfStore.load()
    agent = InsuranceAgent(make_llm(), ToolBox(default_tools(store)))
    result = agent.invoke(question)
    if result.get("needs_human"):
        print("STATUS: needs_human")
        print("REASONS:", result.get("critique", {}).get("reasons"))
        print("DRAFT:", result.get("draft"))
    else:
        print("ANSWER:", result.get("answer"))
        print("TOP HITS:")
        for h in result.get("hits", [])[:3]:
            print(f"  {h['score']:.3f} {h['source']}#{h['heading']}")
    print("TRACE:")
    print(json.dumps(result.get("trace", []), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
