"""Paths and settings. No hidden global state beyond env defaults."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
POLICY_DIR = DATA_DIR / "policies"
DB_PATH = DATA_DIR / "products.sqlite"
INDEX_PATH = DATA_DIR / "tfidf.joblib"
EVAL_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"

load_dotenv(PROJECT_ROOT / ".env", override=False)


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


LLM_PROVIDER = env("LLM_PROVIDER", "mock").lower()
OLLAMA_URL = env("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = env("OLLAMA_MODEL", "gemma3")
OPENAI_BASE_URL = env("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_API_KEY = env("OPENAI_API_KEY")
OPENAI_MODEL = env("OPENAI_MODEL", "gpt-4o-mini")

RETRIEVAL_MIN_SCORE = float(env("RETRIEVAL_MIN_SCORE", "0.08"))
RETRIEVAL_TOP_K = int(env("RETRIEVAL_TOP_K", "4"))
MAX_RETRIES = int(env("MAX_RETRIES", "2"))
