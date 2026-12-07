"""Hybrid retrieval module combining ChromaDB Dense Search + BM25 Sparse Search with RRF.

Provides AtlasCourseRetriever, a subclass of langchain_core.retrievers.BaseRetriever.
Ensures consistent 1-based ranking for RRF (k=60), filters only active document versions,
validates embedding provider compatibility, and returns rich source metadata.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

import config
from rag.indexer import EmbeddingProviderMismatchError, reconstruct_payload_from_chroma

logger = logging.getLogger(__name__)


@dataclass
class ScoredPoint:
    """Lightweight container representing a scored dense or sparse retrieval candidate."""
    id: str
    score: float
    payload: Dict[str, Any]


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text preserving compound standard codes (e.g. E5-PRO-VD-06, 5.GR.C.4, RI.5.1) and words."""
    cleaned = (text or "").lower().strip()
    if not cleaned:
        return []
    code_tokens = re.findall(r"\b[a-z0-9]+(?:[.-][a-z0-9]+)+\b", cleaned)
    word_tokens = re.findall(r"\b[a-z0-9]{2,}\b", cleaned)
    return code_tokens + word_tokens


def compute_bm25_scores(
    query: str,
    candidates: List[Dict[str, Any]],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[ScoredPoint]:
    """Rank course chunks using Okapi BM25 with non-negative smoothed IDF."""
    query_tokens = tokenize_for_bm25(query)
    if not query_tokens or not candidates:
        return []

    unique_query_terms = set(query_tokens)
    doc_tokens_list: List[List[str]] = []
    doc_freqs: Counter[str] = Counter()

    for item in candidates:
        payload = item["payload"]
        doc_text = f"{payload.get('chunk_text', '')} {payload.get('section_heading') or ''}"
        tokens = tokenize_for_bm25(doc_text)
        doc_tokens_list.append(tokens)
        for term in set(tokens):
            if term in unique_query_terms:
                doc_freqs[term] += 1

    num_docs = len(candidates)
    avgdl = sum(len(t) for t in doc_tokens_list) / max(1, num_docs)
    if avgdl == 0:
        return []

    scored: List[ScoredPoint] = []
    for item, tokens in zip(candidates, doc_tokens_list):
        if not tokens:
            continue
        tf_counts = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in unique_query_terms:
            tf = tf_counts.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            # Lucene-style non-negative BM25 IDF guarantees positive scores even when N == 1
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / denom)

        if score > 0.0:
            scored.append(
                ScoredPoint(
                    id=str(item["point_id"]),
                    score=float(score),
                    payload=item["payload"],
                )
            )

    scored.sort(key=lambda sp: sp.score, reverse=True)
    return scored


def compute_rrf_scores(
    dense_results: List[Any],
    sparse_results: List[Any],
    k: int = config.RRF_K,
) -> List[Dict[str, Any]]:
    """Compute Reciprocal Rank Fusion scores using consistent 1-based ranks.

    Formula: RRF_score(d) = sum(1.0 / (k + rank_m(d))) for m in {dense, sparse}
    where rank_m starts at 1.
    """
    fused: Dict[str, Dict[str, Any]] = {}

    # 1-based rank for dense candidates
    for rank_1_based, point in enumerate(dense_results, start=1):
        pid = str(point.id)
        if pid not in fused:
            fused[pid] = {
                "point_id": pid,
                "payload": point.payload or {},
                "dense_score": point.score,
                "dense_rank": rank_1_based,
                "sparse_score": None,
                "sparse_rank": None,
                "rrf_score": 0.0,
            }
        else:
            fused[pid]["dense_score"] = point.score
            fused[pid]["dense_rank"] = rank_1_based
        fused[pid]["rrf_score"] += 1.0 / (k + rank_1_based)

    # 1-based rank for sparse candidates
    for rank_1_based, point in enumerate(sparse_results, start=1):
        pid = str(point.id)
        if pid not in fused:
            fused[pid] = {
                "point_id": pid,
                "payload": point.payload or {},
                "dense_score": None,
                "dense_rank": None,
                "sparse_score": point.score,
                "sparse_rank": rank_1_based,
                "rrf_score": 0.0,
            }
        else:
            fused[pid]["sparse_score"] = point.score
            fused[pid]["sparse_rank"] = rank_1_based
        fused[pid]["rrf_score"] += 1.0 / (k + rank_1_based)

    sorted_candidates = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )
    return sorted_candidates


class AtlasCourseRetriever(BaseRetriever):
    """LangChain BaseRetriever backed by local ChromaDB dense + BM25 sparse hybrid retrieval."""

    collection: Optional[Any] = Field(default=None, description="ChromaDB Collection instance")
    chroma_client: Optional[Any] = Field(default=None, description="ChromaDB PersistentClient instance")
    embedding_engine: Any = Field(description="Active embedding provider instance")
    course_id: str = Field(description="Target course identifier to filter chunks")
    collection_name: str = Field(default_factory=config.get_chroma_collection_name)
    dense_limit: int = Field(default=config.DENSE_CANDIDATE_LIMIT)
    sparse_limit: int = Field(default=config.SPARSE_CANDIDATE_LIMIT)
    final_k: int = Field(default=config.FINAL_RETRIEVAL_K)
    rrf_k: int = Field(default=config.RRF_K)
    expected_embedding_provider: Optional[str] = Field(default=None)
    expected_embedding_model: Optional[str] = Field(default=None)
    expected_embedding_dimensions: Optional[int] = Field(default=None)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_collection(self) -> Any:
        if self.collection is not None:
            return self.collection
        if self.chroma_client is not None:
            return self.chroma_client.get_collection(self.collection_name)
        raise RuntimeError("AtlasCourseRetriever requires either 'collection' or 'chroma_client'.")

    def _build_course_where(self, document_id: Optional[str] = None) -> Dict[str, Any]:
        """Construct ChromaDB metadata filter enforcing course_id and is_active=True."""
        conditions: List[Dict[str, Any]] = [
            {"course_id": self.course_id},
            {"is_active": True},
        ]
        if document_id:
            conditions.append({"document_id": document_id})
        return {"$and": conditions}

    def _validate_indexed_embedding_provider(self, collection: Any) -> None:
        """Prevent retrieval when indexed vectors were created by a different embedding provider."""
        expected_provider = self.expected_embedding_provider or getattr(
            self.embedding_engine, "provider_name", None
        )
        expected_model = self.expected_embedding_model or getattr(
            self.embedding_engine, "model_name", None
        )
        expected_dims = self.expected_embedding_dimensions or getattr(
            self.embedding_engine, "dimensions", None
        )

        if expected_provider != "bedrock":
            raise EmbeddingProviderMismatchError(
                f"Cannot retrieve from collection '{self.collection_name}': expected embedding provider "
                f"must be 'bedrock' (got {expected_provider!r})."
            )

        col_meta = getattr(collection, "metadata", None) or {}
        col_provider = col_meta.get("embedding_provider")
        col_model = col_meta.get("embedding_model")
        col_dims = col_meta.get("embedding_dimensions")

        if col_provider and col_provider != expected_provider:
            raise EmbeddingProviderMismatchError(
                f"Cannot retrieve from collection '{self.collection_name}': collection uses "
                f"embedding provider '{col_provider}' (model={col_model}), while active "
                f"provider is '{expected_provider}'. Re-index course content using '{expected_provider}'."
            )
        if expected_dims is not None and col_dims is not None and int(col_dims) != expected_dims:
            raise EmbeddingProviderMismatchError(
                f"Cannot retrieve from collection '{self.collection_name}': collection vector dimensions "
                f"({col_dims}) do not match active provider dimensions ({expected_dims})."
            )
        if expected_model is not None and col_model is not None and col_model != expected_model:
            raise EmbeddingProviderMismatchError(
                f"Cannot retrieve from collection '{self.collection_name}': collection model "
                f"'{col_model}' does not match active model '{expected_model}'."
            )

        res = collection.get(
            where=self._build_course_where(),
            limit=5,
            include=["metadatas"],
        )
        metadatas = res.get("metadatas") or []
        if not metadatas:
            res = collection.get(limit=5, include=["metadatas"])
            metadatas = res.get("metadatas") or []

        for meta in metadatas:
            if not meta:
                continue
            indexed_provider = meta.get("embedding_provider") or "legacy_untagged"
            indexed_model = meta.get("embedding_model")
            indexed_dims = meta.get("embedding_dimensions")

            if indexed_provider != expected_provider:
                raise EmbeddingProviderMismatchError(
                    f"Cannot retrieve from collection '{self.collection_name}': indexed vectors use "
                    f"embedding provider '{indexed_provider}' (model={indexed_model}), while active "
                    f"provider is '{expected_provider}'. Re-index course content using '{expected_provider}'."
                )
            if expected_dims is not None and indexed_dims is not None and int(indexed_dims) != expected_dims:
                raise EmbeddingProviderMismatchError(
                    f"Cannot retrieve from collection '{self.collection_name}': indexed vector dimensions "
                    f"({indexed_dims}) do not match active provider dimensions ({expected_dims})."
                )
            if expected_model is not None and indexed_model is not None and indexed_model != expected_model:
                raise EmbeddingProviderMismatchError(
                    f"Cannot retrieve from collection '{self.collection_name}': indexed model "
                    f"'{indexed_model}' does not match active model '{expected_model}'."
                )

    def hybrid_search(
        self,
        query: str,
        document_id: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Execute hybrid search combining ChromaDB cosine dense search + BM25 sparse search + RRF."""
        collection = self._get_collection()
        self._validate_indexed_embedding_provider(collection)

        k_out = top_k or self.final_k
        course_where = self._build_course_where(document_id)

        # Fetch active course chunks for sparse BM25 & exact candidate count check
        active_data = collection.get(
            where=course_where,
            include=["documents", "metadatas"],
        )
        active_ids = active_data.get("ids") or []
        active_docs = active_data.get("documents") or []
        active_metas = active_data.get("metadatas") or []

        if not active_ids:
            return []

        active_items: List[Dict[str, Any]] = []
        for pid, doc_text, meta in zip(active_ids, active_docs, active_metas):
            active_items.append(
                {
                    "point_id": str(pid),
                    "payload": reconstruct_payload_from_chroma(meta or {}, doc_text or ""),
                }
            )

        # 1. Dense semantic search in ChromaDB
        dense_vecs, _ = self.embedding_engine.encode_queries([query])
        query_dense = dense_vecs[0].tolist()
        n_dense = min(self.dense_limit, len(active_items))

        dense_query_res = collection.query(
            query_embeddings=[query_dense],
            n_results=n_dense,
            where=course_where,
            include=["documents", "metadatas", "distances"],
        )

        dense_ids = (dense_query_res.get("ids") or [[]])[0]
        dense_docs = (dense_query_res.get("documents") or [[]])[0]
        dense_metas = (dense_query_res.get("metadatas") or [[]])[0]
        dense_dists = (dense_query_res.get("distances") or [[]])[0]

        dense_results: List[ScoredPoint] = []
        for pid, doc_text, meta, dist in zip(dense_ids, dense_docs, dense_metas, dense_dists):
            # ChromaDB cosine space returns distance = 1 - cosine_similarity
            cosine_sim = 1.0 - float(dist)
            dense_results.append(
                ScoredPoint(
                    id=str(pid),
                    score=cosine_sim,
                    payload=reconstruct_payload_from_chroma(meta or {}, doc_text or ""),
                )
            )

        # 2. Sparse keyword search using Okapi BM25
        sparse_results = compute_bm25_scores(
            query=query,
            candidates=active_items,
        )[: self.sparse_limit]

        # 3. Reciprocal Rank Fusion
        fused = compute_rrf_scores(dense_results, sparse_results, k=self.rrf_k)
        return fused[:k_out]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        """LangChain BaseRetriever interface returning Document instances."""
        fused_results = self.hybrid_search(query)

        documents: List[Document] = []
        for r in fused_results:
            payload = r["payload"]
            chunk_text = payload.get("chunk_text", "")
            metadata = {
                "course_id": payload.get("course_id"),
                "document_id": payload.get("document_id"),
                "document_version": payload.get("document_version"),
                "filename": payload.get("filename"),
                "page_number": payload.get("page_number"),
                "section_heading": payload.get("section_heading"),
                "chunk_id": payload.get("chunk_id"),
                "chunk_index": payload.get("chunk_index"),
                "token_count": payload.get("token_count"),
                "rrf_score": r["rrf_score"],
                "dense_score": r["dense_score"],
                "dense_rank": r["dense_rank"],
                "sparse_score": r["sparse_score"],
                "sparse_rank": r["sparse_rank"],
            }
            documents.append(Document(page_content=chunk_text, metadata=metadata))

        return documents
