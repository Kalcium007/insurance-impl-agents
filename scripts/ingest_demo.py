#!/usr/bin/env python3
"""Ingest data/policies/*.md and seed data/products.sqlite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from impl_agents.config import POLICY_DIR, DB_PATH, INDEX_PATH
from impl_agents.ingest import load_policy_dir
from impl_agents.store import TfidfStore, seed_db


def main() -> None:
    chunks = load_policy_dir(POLICY_DIR)
    print(f"chunked {len(chunks)} pieces from {POLICY_DIR}")
    for c in chunks[:5]:
        print(f"  {c.source}#{c.heading} ({len(c.text)} chars)")

    store = TfidfStore()
    store.fit(chunks)
    store.save(INDEX_PATH)
    print(f"wrote {INDEX_PATH}")

    seed_db(DB_PATH)
    print(f"seeded {DB_PATH}")


if __name__ == "__main__":
    main()
