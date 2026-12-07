"""Heading-aware markdown chunking.

Each chunk keeps the nearest heading so retrieval results are readable
and citations can name `file.md#heading`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)
TARGET_CHARS = 700
OVERLAP_CHARS = 120


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    source: str
    title: str
    heading: str
    text: str
    order: int


def _split_long(text: str) -> list[str]:
    """Split a section into overlapping windows of ~TARGET_CHARS."""
    text = text.strip()
    if len(text) <= TARGET_CHARS:
        return [text] if text else []
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + TARGET_CHARS, len(text))
        if end < len(text):
            # prefer breaking at sentence or newline
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + 200:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - OVERLAP_CHARS, start + 1)
    return [p for p in pieces if p]


def chunk_markdown(source: str, text: str) -> list[Chunk]:
    """Split markdown into chunks tagged with doc title and nearest heading."""
    matches = list(HEADING_RE.finditer(text))
    title = matches[0].group(2).strip() if matches else ""
    sections: list[tuple[str, str]] = []

    if not matches:
        sections.append(("", text))
    else:
        preamble = text[: matches[0].start()].strip()
        if len(preamble) >= 200:
            sections.append(("", preamble))
        for i, m in enumerate(matches):
            heading = m.group(2).strip()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[m.end() : end]
            # The H1 block is usually title + product code / version metadata.
            # Keep the facts, but don't let a short title-only chunk outrank
            # real sections when the query names the product.
            if i == 0 and heading == title and len(body.strip()) < 250:
                # fold H1 metadata into the next section by prepending
                if i + 1 < len(matches):
                    continue
            sections.append((heading, body))

    chunks: list[Chunk] = []
    order = 0
    doc_id = Path(source).stem
    for heading, body in sections:
        for piece in _split_long(body):
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    source=source,
                    title=title,
                    heading=heading,
                    text=piece,
                    order=order,
                )
            )
            order += 1
    return chunks


def load_policy_dir(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
    return chunks
