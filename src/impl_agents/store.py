"""TF-IDF vector store + SQLite product/config database.

TF-IDF is a deliberate offline default: the graph and tests run without
model downloads or API keys. Swap `TfidfStore` for a sentence-transformer
without changing the LangGraph layer.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import DB_PATH, INDEX_PATH
from .ingest import Chunk


class TfidfStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._vec: TfidfVectorizer | None = None
        self._matrix: np.ndarray | None = None

    def fit(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("no chunks to fit")
        self.chunks = list(chunks)
        self._vec = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        # Title + heading carry the discriminative terms (product name, Maternity).
        # Embedding body-only loses those; embedding the filename made every
        # motor chunk compete with the title chunk.
        corpus = [f"{c.title} {c.heading} {c.text}" for c in self.chunks]
        self._matrix = self._vec.fit_transform(corpus)

    def save(self, path: Path = INDEX_PATH) -> None:
        if self._vec is None or self._matrix is None:
            raise RuntimeError("fit() before save()")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [asdict(c) for c in self.chunks],
            "matrix": self._matrix,
            "vectorizer": self._vec,
        }
        # joblib handles scipy sparse; fall back to pickle
        import pickle

        with path.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> "TfidfStore":
        import pickle

        with path.open("rb") as f:
            payload = pickle.load(f)
        store = cls()
        store.chunks = [Chunk(**c) for c in payload["chunks"]]
        store._vec = payload["vectorizer"]
        store._matrix = payload["matrix"]
        return store

    def search(self, query: str, k: int = 4) -> list[dict]:
        """Return top-k {chunk, score, source, heading} dicts."""
        if self._vec is None or self._matrix is None:
            raise RuntimeError("index not fitted")
        qv = self._vec.transform([query])
        scores = cosine_similarity(qv, self._matrix).ravel()
        order = np.argsort(scores)[::-1][:k]
        hits: list[dict] = []
        for idx in order:
            chunk = self.chunks[int(idx)]
            display = f"{chunk.heading}: {chunk.text}" if chunk.heading else chunk.text
            hits.append(
                {
                    "text": display,
                    "source": chunk.source,
                    "heading": chunk.heading,
                    "doc_id": chunk.doc_id,
                    "score": float(scores[int(idx)]),
                    "citation": f"[source: {chunk.source}#{chunk.heading}]",
                }
            )
        return hits


PRODUCTS = [
    {
        "product_code": "AEGIS-MOTOR-COMP",
        "name": "Aegis Motor Comprehensive",
        "line": "motor",
        "base_od_premium": 8500.0,
        "currency": "INR",
        "status": "active",
        "min_idv": 250000,
        "max_idv": 2500000,
    },
    {
        "product_code": "AEGIS-HEALTH-IND",
        "name": "Aegis Health Individual",
        "line": "health",
        "base_od_premium": 0.0,
        "currency": "INR",
        "status": "active",
        "min_idv": 0,
        "max_idv": 0,
    },
]

RIDERS = [
    {"product_code": "AEGIS-MOTOR-COMP", "rider_code": "ENGINE_PROTECT", "extra_premium": 2100.0},
    {"product_code": "AEGIS-MOTOR-COMP", "rider_code": "ZERO_DEP", "extra_premium": 3400.0},
    {"product_code": "AEGIS-MOTOR-COMP", "rider_code": "ROADSIDE", "extra_premium": 650.0},
]

NCB_BANDS = [
    {"years": 1, "pct": 0.0},
    {"years": 2, "pct": 0.20},
    {"years": 3, "pct": 0.25},
    {"years": 4, "pct": 0.35},
    {"years": 5, "pct": 0.45},
]


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def seed_db(path: Path = DB_PATH) -> None:
    conn = connect(path)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS products (
            product_code TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            line TEXT NOT NULL,
            base_od_premium REAL NOT NULL,
            currency TEXT NOT NULL,
            status TEXT NOT NULL,
            min_idv INTEGER NOT NULL,
            max_idv INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS riders (
            product_code TEXT NOT NULL,
            rider_code TEXT NOT NULL,
            extra_premium REAL NOT NULL,
            PRIMARY KEY (product_code, rider_code)
        );
        CREATE TABLE IF NOT EXISTS ncb_bands (
            years INTEGER PRIMARY KEY,
            pct REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS network_garages (
            garage_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            cashless INTEGER NOT NULL
        );
        """
    )
    conn.executemany(
        "INSERT OR REPLACE INTO products VALUES (:product_code, :name, :line, :base_od_premium, :currency, :status, :min_idv, :max_idv)",
        PRODUCTS,
    )
    conn.executemany(
        "INSERT OR REPLACE INTO riders VALUES (:product_code, :rider_code, :extra_premium)",
        RIDERS,
    )
    conn.executemany(
        "INSERT OR REPLACE INTO ncb_bands VALUES (:years, :pct)",
        NCB_BANDS,
    )
    conn.executemany(
        "INSERT OR REPLACE INTO network_garages VALUES (?, ?, ?, ?)",
        [
            ("GAR-CHN-001", "Aegis Approved Motors", "Chennai", 1),
            ("GAR-CBE-002", "Coimbatore Car Care", "Coimbatore", 1),
            ("GAR-MAA-003", "City Motors Out-of-Network", "Madurai", 0),
        ],
    )
    conn.commit()
    conn.close()


def get_product(product_code: str, path: Path = DB_PATH) -> dict | None:
    conn = connect(path)
    row = conn.execute(
        "SELECT * FROM products WHERE product_code = ?", (product_code,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_riders(product_code: str, path: Path = DB_PATH) -> list[dict]:
    conn = connect(path)
    rows = conn.execute(
        "SELECT rider_code, extra_premium FROM riders WHERE product_code = ?",
        (product_code,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def ncb_pct(ncb_years: int, path: Path = DB_PATH) -> float:
    conn = connect(path)
    row = conn.execute(
        "SELECT pct FROM ncb_bands WHERE years <= ? ORDER BY years DESC LIMIT 1",
        (max(1, ncb_years),),
    ).fetchone()
    conn.close()
    return float(row["pct"]) if row else 0.0


def calc_premium(
    product_code: str,
    idv: float,
    ncb_years: int = 1,
    riders: list[str] | None = None,
    path: Path = DB_PATH,
) -> dict:
    """Deterministic premium: base * (idv/1_000_000) * (1-ncb) + riders."""
    product = get_product(product_code, path)
    if not product:
        raise ValueError(f"unknown product_code={product_code}")
    if product["line"] != "motor":
        raise ValueError("calc_premium is only implemented for motor products")
    if not (product["min_idv"] <= idv <= product["max_idv"]):
        raise ValueError(
            f"idv {idv} outside {product['min_idv']}–{product['max_idv']}"
        )
    rider_extra = 0.0
    known = {r["rider_code"]: r["extra_premium"] for r in get_riders(product_code, path)}
    for code in riders or []:
        if code not in known:
            raise ValueError(f"unknown rider {code}")
        rider_extra += known[code]
    ncb = ncb_pct(ncb_years, path)
    od = product["base_od_premium"] * (idv / 1_000_000.0) * (1.0 - ncb)
    total = od + rider_extra
    return {
        "product_code": product_code,
        "idv": idv,
        "ncb_years": ncb_years,
        "ncb_pct": ncb,
        "own_damage": round(od, 2),
        "riders_extra": round(rider_extra, 2),
        "total": round(total, 2),
        "currency": product["currency"],
    }


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
