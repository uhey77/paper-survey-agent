from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from survey_agent.models import Paper, PaperSummary


class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Small deterministic embedding to keep the local KB self-contained."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    @staticmethod
    def name() -> str:
        return "paper-survey-hashing"

    @staticmethod
    def build_from_config(config: dict[str, int]) -> "HashingEmbeddingFunction":
        return HashingEmbeddingFunction(dimensions=config.get("dimensions", 256))

    def get_config(self) -> dict[str, int]:
        return {"dimensions": self.dimensions}

    def __call__(self, input: Documents) -> Embeddings:
        return [_hash_text(document, self.dimensions) for document in input]


class KnowledgeBase:
    def __init__(self, base_dir: str | Path = "data") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path = self.base_dir / "papers.sqlite3"
        self.chroma_dir = self.base_dir / "chroma"
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.sqlite_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

        self._chroma = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._chroma.get_or_create_collection(
            name="paper_summaries",
            embedding_function=HashingEmbeddingFunction(),
            metadata={"description": "arXiv paper summaries"},
        )

    def close(self) -> None:
        self._conn.close()

    def save_many(self, summaries: Iterable[PaperSummary], query: str) -> int:
        count = 0
        for summary in summaries:
            self.save_summary(summary, query)
            count += 1
        return count

    def save_summary(self, summary: PaperSummary, query: str) -> None:
        now = datetime.now(UTC).isoformat()
        paper = summary.paper
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO papers (
                    arxiv_id, title, authors_json, abstract, pdf_url, entry_url,
                    published, categories_json, query, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(arxiv_id) DO UPDATE SET
                    title = excluded.title,
                    authors_json = excluded.authors_json,
                    abstract = excluded.abstract,
                    pdf_url = excluded.pdf_url,
                    entry_url = excluded.entry_url,
                    published = excluded.published,
                    categories_json = excluded.categories_json,
                    query = excluded.query,
                    updated_at = excluded.updated_at
                """,
                (
                    paper.arxiv_id,
                    paper.title,
                    json.dumps(paper.authors, ensure_ascii=False),
                    paper.abstract,
                    paper.pdf_url,
                    paper.entry_url,
                    paper.published.isoformat() if paper.published else None,
                    json.dumps(paper.categories, ensure_ascii=False),
                    query,
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO summaries (arxiv_id, summary, model, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(arxiv_id) DO UPDATE SET
                    summary = excluded.summary,
                    model = excluded.model,
                    updated_at = excluded.updated_at
                """,
                (paper.arxiv_id, summary.summary, summary.model, now),
            )

        self._collection.upsert(
            ids=[_document_id(paper)],
            documents=[summary.as_document()],
            metadatas=[
                {
                    "arxiv_id": paper.arxiv_id,
                    "title": paper.title,
                    "authors": paper.authors_text,
                    "categories": ",".join(paper.categories),
                    "query": query,
                    "pdf_url": paper.pdf_url,
                    "entry_url": paper.entry_url,
                    "published": paper.published.isoformat() if paper.published else "",
                    "model": summary.model,
                    "updated_at": now,
                }
            ],
        )

    def search(self, text: str, n_results: int = 5) -> list[dict[str, object]]:
        results = self._collection.query(query_texts=[text], n_results=n_results)
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        return [
            {"document": document, "metadata": metadata, "distance": distance}
            for document, metadata, distance in zip(documents, metadatas, distances)
        ]

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    arxiv_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    authors_json TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    pdf_url TEXT NOT NULL,
                    entry_url TEXT NOT NULL,
                    published TEXT,
                    categories_json TEXT NOT NULL,
                    query TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS summaries (
                    arxiv_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    model TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(arxiv_id) REFERENCES papers(arxiv_id)
                )
                """
            )


def _document_id(paper: Paper) -> str:
    return hashlib.sha1(paper.arxiv_id.encode("utf-8")).hexdigest()


def _hash_text(text: str, dimensions: int) -> list[float]:
    vector = [0.0] * dimensions
    tokens = text.lower().split()
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign

    norm = sum(value * value for value in vector) ** 0.5
    if norm == 0:
        return vector

    return [value / norm for value in vector]
