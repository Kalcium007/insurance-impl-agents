from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest

from impl_agents.graph import InsuranceAgent
from impl_agents.ingest import load_policy_dir
from impl_agents.llm import MockLLM
from impl_agents.store import TfidfStore, seed_db
from impl_agents.tools import ToolBox, default_tools
from impl_agents.config import POLICY_DIR, DB_PATH


@pytest.fixture(scope="session")
def store() -> TfidfStore:
    chunks = load_policy_dir(POLICY_DIR)
    assert chunks, "no policy chunks — check data/policies"
    s = TfidfStore()
    s.fit(chunks)
    return s


@pytest.fixture(scope="session")
def seeded_db() -> None:
    seed_db(DB_PATH)


@pytest.fixture()
def agent(store: TfidfStore, seeded_db) -> InsuranceAgent:
    return InsuranceAgent(MockLLM(), ToolBox(default_tools(store)))
