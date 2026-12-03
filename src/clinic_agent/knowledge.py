"""FAQ retrieval.

The default backend is local and dependency-free so the agent runs (and the
test suite passes) without Pinecone or an embedding API. Vector search is still
available behind the ``pinecone`` extra for production deployments.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from clinic_agent.config import Settings
from clinic_agent.errors import ValidationError
from clinic_agent.models import FAQEntry

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "please",
        "should",
        "so",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "us",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def load_faq(data_dir: Path) -> list[FAQEntry]:
    path = data_dir / "faq.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValidationError(f"FAQ data not found at {path}.") from exc
    except json.JSONDecodeError as exc:
        raise ValidationError(f"FAQ data at {path} is not valid JSON.") from exc
    return [FAQEntry.model_validate(item) for item in raw]


def _tokens(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in _STOPWORDS]


class KnowledgeBase(Protocol):
    def search(self, question: str, limit: int = 3) -> list[FAQEntry]: ...


class LocalFAQKnowledgeBase:
    """Small BM25-like retriever over the bundled question/answer pairs."""

    def __init__(self, entries: Iterable[FAQEntry]) -> None:
        self.entries = list(entries)
        self._docs = [_tokens(f"{entry.question} {entry.answer}") for entry in self.entries]
        document_frequency: dict[str, int] = {}
        for doc in self._docs:
            for token in set(doc):
                document_frequency[token] = document_frequency.get(token, 0) + 1
        count = max(len(self._docs), 1)
        self._idf = {
            token: math.log((count + 1) / (frequency + 1)) + 1
            for token, frequency in document_frequency.items()
        }

    def _score(self, query: list[str], doc: list[str]) -> float:
        if not query or not doc:
            return 0.0
        doc_vocabulary = set(doc)
        matched = [token for token in set(query) if token in doc_vocabulary]
        coverage = len(matched) / len(set(query))
        weight = sum(self._idf.get(token, 1.0) for token in matched)
        return coverage * weight / math.sqrt(len(doc))

    def search(self, question: str, limit: int = 3) -> list[FAQEntry]:
        query = _tokens(question)
        if not query:
            return []
        ranked = sorted(
            (
                (self._score(query, doc), entry)
                for doc, entry in zip(self._docs, self.entries, strict=True)
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        top_score = ranked[0][0] if ranked else 0.0
        if top_score <= 0:
            return []
        cutoff = top_score * 0.45
        return [entry for score, entry in ranked[:limit] if score >= cutoff]


class PineconeKnowledgeBase:
    """Vector-search backend; requires the ``pinecone`` extra."""

    def __init__(self, settings: Settings) -> None:
        try:
            from langchain_openai import OpenAIEmbeddings
            from langchain_pinecone import PineconeVectorStore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ValidationError(
                "Pinecone backend requires the pinecone extra: "
                "pip install 'clinic-agent[pinecone,openai]'."
            ) from exc

        self._store = PineconeVectorStore(
            index_name=settings.pinecone_index_name,
            embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
        )

    def search(self, question: str, limit: int = 3) -> list[FAQEntry]:
        documents = self._store.similarity_search(question, k=limit)
        entries: list[FAQEntry] = []
        for document in documents:
            question_text = str(document.metadata.get("question", "")).strip()
            answer = document.page_content.strip()
            if question_text and answer:
                entries.append(FAQEntry(question=question_text, answer=answer))
        return entries


def build_knowledge_base(settings: Settings) -> KnowledgeBase:
    if settings.faq_backend == "pinecone":
        return PineconeKnowledgeBase(settings)
    return LocalFAQKnowledgeBase(load_faq(settings.data_dir))
