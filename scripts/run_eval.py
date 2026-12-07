#!/usr/bin/env python3
"""Run eval/questions.jsonl through the agent and print a report."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from impl_agents.evaluate import print_report, run_all
from impl_agents.graph import InsuranceAgent
from impl_agents.llm import make_llm
from impl_agents.store import TfidfStore
from impl_agents.tools import ToolBox, default_tools


def main() -> None:
    store = TfidfStore.load()
    agent = InsuranceAgent(make_llm(), ToolBox(default_tools(store)))
    report = run_all(agent)
    print_report(report)
    if report["passed"] < report["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
