"""Hybrid retrieval module combining Dense + Sparse search with Reciprocal Rank Fusion (RRF).

Provides AtlasCourseRetriever, a subclass of langchain_core.retrievers.BaseRetriever.
Ensures consistent 1-based ranking for RRF (k=60), filters only active document versions,
and returns rich source metadata (filename, page number, section heading, provenance).
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field
from qdrant_client import QdrantClient
from qdrant_client.http import models

import config

logger = logging.getLogger(__name__)


def compute_rrf_scores(
    dense_results: List[models.ScoredPoint],
    sparse_results: List[models.ScoredPoint],
    k: int = config.RRF_K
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
                "rrf_score": 0.0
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
                "rrf_score": 0.0
            }
        else:
            fused[pid]["sparse_score"] = point.score
            fused[pid]["sparse_rank"] = rank_1_based
        fused[pid]["rrf_score"] += 1.0 / (k + rank_1_based)

    # Sort candidates by descending RRF score
    sorted_candidates = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )
    return sorted_candidates


class AtlasCourseRetriever(BaseRetriever):
    """LangChain BaseRetriever backed by local Qdrant hybrid retrieval."""

    qdrant_client: Any = Field(description="Instance of QdrantClient")
    embedding_engine: Any = Field(description="Instance of EmbeddingEngine")
    course_id: str = Field(description="Target course identifier to filter chunks")
    collection_name: str = Field(default=config.QDRANT_COLLECTION_NAME)
    dense_limit: int = Field(default=config.DENSE_CANDIDATE_LIMIT)
    sparse_limit: int = Field(default=config.SPARSE_CANDIDATE_LIMIT)
    final_k: int = Field(default=config.FINAL_RETRIEVAL_K)
    rrf_k: int = Field(default=config.RRF_K)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _build_course_filter(self, document_id: Optional[str] = None) -> models.Filter:
        """Construct filter enforcing course_id and is_active=True."""
        conditions = [
            models.FieldCondition(key="course_id", match=models.MatchValue(value=self.course_id)),
            models.FieldCondition(key="is_active", match=models.MatchValue(value=True)),
        ]
        if document_id:
            conditions.append(
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            )
        return models.Filter(must=conditions)

    def hybrid_search(
        self,
        query: str,
        document_id: Optional[str] = None,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Execute hybrid search using dense and sparse query embeddings + Python RRF."""
        k_out = top_k or self.final_k

        # Generate query embeddings (1 query)
        dense_vecs, sparse_vecs = self.embedding_engine.encode_queries([query])
        query_dense = dense_vecs[0].tolist()
        query_sparse_indices, query_sparse_values = sparse_vecs[0]

        course_filter = self._build_course_filter(document_id)

        # 1. Dense search
        dense_res = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_dense,
            using=config.DENSE_VECTOR_NAME,
            query_filter=course_filter,
            limit=self.dense_limit,
            with_payload=True
        )
        dense_results = dense_res.points

        # 2. Sparse search
        sparse_res = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(
                indices=query_sparse_indices,
                values=query_sparse_values
            ),
            using=config.SPARSE_VECTOR_NAME,
            query_filter=course_filter,
            limit=self.sparse_limit,
            with_payload=True
        )
        sparse_results = sparse_res.points

        # 3. Reciprocal Rank Fusion
        fused = compute_rrf_scores(dense_results, sparse_results, k=self.rrf_k)
        return fused[:k_out]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None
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

