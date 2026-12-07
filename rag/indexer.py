"""ChromaDB local persistent storage indexer.

Configures cosine similarity collections isolated by embedding provider, model,
and dimensions. Implements safe version-based document replacement: new document
chunks are fully upserted and verified before previous versions or stale course
documents are pruned. Also provides SHA-256 hash deduplication.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings
import numpy as np

import config
from rag.chunker import CourseChunk

logger = logging.getLogger(__name__)


class EmbeddingProviderMismatchError(ValueError):
    """Raised when indexed vector metadata/dimensions conflict with the active embedding provider."""


def reconstruct_payload_from_chroma(metadata: Dict[str, Any], document_text: str) -> Dict[str, Any]:
    """Reconstruct a normalized evidence payload dictionary from ChromaDB metadata and document."""
    payload = dict(metadata or {})
    payload["chunk_text"] = document_text or ""
    if payload.get("section_heading") is None:
        payload["section_heading"] = ""
    return payload


class CourseIndexer:
    """Manages course chunks in local persistent ChromaDB."""

    def __init__(
        self,
        chroma_path: Optional[str] = None,
        collection_name: Optional[str] = None,
        vector_dim: Optional[int] = None,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        qdrant_path: Optional[str] = None,
    ):
        self.chroma_path = str(chroma_path or qdrant_path or config.CHROMA_DIR)
        self.embedding_provider = embedding_provider or config.get_active_embedding_provider()
        if self.embedding_provider != "bedrock":
            raise EmbeddingProviderMismatchError(
                f"Unsupported embedding provider '{self.embedding_provider}'. "
                "Only 'bedrock' (AWS Bedrock Amazon Titan Text Embeddings V2) is supported."
            )
        self.embedding_model = embedding_model or config.get_active_embedding_model_id(self.embedding_provider)
        self.vector_dim = (
            int(vector_dim)
            if vector_dim is not None
            else config.get_active_embedding_dimensions(self.embedding_provider)
        )
        self.collection_name = collection_name or config.get_chroma_collection_name(
            provider=self.embedding_provider,
            dimensions=self.vector_dim,
        )
        self.client = chromadb.PersistentClient(
            path=self.chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """Create or load ChromaDB collection and verify embedding metadata compatibility."""
        collection_metadata = {
            "hnsw:space": "cosine",
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_dimensions": int(self.vector_dim),
        }
        collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata=collection_metadata,
            embedding_function=None,
        )
        existing_meta = collection.metadata or {}
        existing_provider = existing_meta.get("embedding_provider")
        existing_model = existing_meta.get("embedding_model")
        existing_dims = existing_meta.get("embedding_dimensions")

        if existing_provider and existing_provider != self.embedding_provider:
            raise EmbeddingProviderMismatchError(
                f"ChromaDB collection '{self.collection_name}' is configured for embedding provider "
                f"'{existing_provider}', which is incompatible with active provider '{self.embedding_provider}'."
            )
        if existing_dims is not None and int(existing_dims) != self.vector_dim:
            raise EmbeddingProviderMismatchError(
                f"ChromaDB collection '{self.collection_name}' has vector dimension {existing_dims}, "
                f"which is incompatible with configured provider '{self.embedding_provider}' "
                f"(expected dimension {self.vector_dim}). Use a separate collection or re-index."
            )
        if existing_model and self.embedding_model and existing_model != self.embedding_model:
            raise EmbeddingProviderMismatchError(
                f"ChromaDB collection '{self.collection_name}' is configured for model '{existing_model}', "
                f"which conflicts with active model '{self.embedding_model}'."
            )
        return collection

    def validate_collection_embedding_compatibility(
        self,
        expected_provider: str,
        expected_model: Optional[str] = None,
        expected_dimensions: Optional[int] = None,
        course_id: Optional[str] = None,
    ) -> None:
        """Prevent mixing or querying incompatible embedding providers inside the same collection."""
        col_meta = self.collection.metadata or {}
        col_provider = col_meta.get("embedding_provider")
        col_model = col_meta.get("embedding_model")
        col_dims = col_meta.get("embedding_dimensions")

        if col_provider and col_provider != expected_provider:
            raise EmbeddingProviderMismatchError(
                f"Embedding provider mismatch in collection '{self.collection_name}': "
                f"collection uses '{col_provider}', active provider is '{expected_provider}'."
            )
        if expected_dimensions is not None and col_dims is not None and int(col_dims) != expected_dimensions:
            raise EmbeddingProviderMismatchError(
                f"Embedding dimension mismatch in collection '{self.collection_name}': "
                f"collection uses {col_dims}, configured dimensions={expected_dimensions}."
            )
        if expected_model is not None and col_model and col_model != expected_model:
            raise EmbeddingProviderMismatchError(
                f"Embedding model mismatch in collection '{self.collection_name}': "
                f"collection uses '{col_model}', configured model='{expected_model}'."
            )

        where_filter = {"course_id": course_id} if course_id else None
        result = self.collection.get(where=where_filter, limit=5, include=["metadatas"])
        metadatas = result.get("metadatas") or []
        if not metadatas and course_id:
            result = self.collection.get(limit=5, include=["metadatas"])
            metadatas = result.get("metadatas") or []

        for meta in metadatas:
            if not meta:
                continue
            indexed_provider = meta.get("embedding_provider") or "legacy_untagged"
            indexed_model = meta.get("embedding_model")
            indexed_dims = meta.get("embedding_dimensions") or self.vector_dim

            if indexed_provider != expected_provider:
                raise EmbeddingProviderMismatchError(
                    f"Embedding provider mismatch in collection '{self.collection_name}': "
                    f"indexed vectors belong to '{indexed_provider}' (model={indexed_model}), "
                    f"but active provider is '{expected_provider}'. "
                    "Re-index into a dedicated collection for the active embedding provider."
                )
            if expected_dimensions is not None and int(indexed_dims) != expected_dimensions:
                raise EmbeddingProviderMismatchError(
                    f"Embedding dimension mismatch in collection '{self.collection_name}': "
                    f"indexed dimensions={indexed_dims}, configured dimensions={expected_dimensions}."
                )
            if expected_model is not None and indexed_model is not None and indexed_model != expected_model:
                raise EmbeddingProviderMismatchError(
                    f"Embedding model mismatch in collection '{self.collection_name}': "
                    f"indexed model='{indexed_model}', configured model='{expected_model}'."
                )

    def close(self):
        """Release local client/collection references without invalidating shared Chroma system cache."""
        self.collection = None
        self.client = None

    def check_document_hash_exists(self, course_id: str, document_hash: str) -> bool:
        """Check if an identical document hash is already indexed and active for this course."""
        res = self.collection.get(
            where={
                "$and": [
                    {"course_id": course_id},
                    {"document_hash": document_hash},
                    {"is_active": True},
                ]
            },
            limit=1,
            include=[],
        )
        return len(res.get("ids") or []) > 0

    def get_latest_document_version(self, course_id: str, document_id: str) -> int:
        """Get the latest recorded version for a document, defaulting to 0 if not yet indexed."""
        res = self.collection.get(
            where={
                "$and": [
                    {"course_id": course_id},
                    {"document_id": document_id},
                ]
            },
            include=["metadatas"],
        )
        max_version = 0
        for meta in res.get("metadatas") or []:
            if meta:
                ver = meta.get("document_version", 1)
                if isinstance(ver, int) and ver > max_version:
                    max_version = ver
        return max_version

    def has_other_active_documents(self, course_id: str, active_document_id: str) -> bool:
        """Return True if other active documents exist for course_id besides active_document_id."""
        res = self.collection.get(
            where={
                "$and": [
                    {"course_id": course_id},
                    {"is_active": True},
                    {"document_id": {"$ne": active_document_id}},
                ]
            },
            limit=1,
            include=[],
        )
        return len(res.get("ids") or []) > 0

    def has_course_content(self, course_id: str) -> bool:
        """Return True if at least one active chunk is indexed for course_id."""
        res = self.collection.get(
            where={
                "$and": [
                    {"course_id": course_id},
                    {"is_active": True},
                ]
            },
            limit=1,
            include=[],
        )
        return len(res.get("ids") or []) > 0

    def upsert_chunks(
        self,
        chunks: List[CourseChunk],
        dense_vectors: np.ndarray,
        sparse_vectors: Optional[List[Tuple[List[int], List[float]]]] = None,
        version: int = 1,
    ) -> int:
        """Upsert chunks with dense embeddings and full metadata into ChromaDB.

        Returns:
            Number of points upserted.
        """
        if not chunks:
            return 0

        if len(dense_vectors.shape) != 2 or dense_vectors.shape[1] != self.vector_dim:
            raise EmbeddingProviderMismatchError(
                f"Dense vector dimension {dense_vectors.shape} does not match collection "
                f"'{self.collection_name}' dimension {self.vector_dim}."
            )

        batch_provider = chunks[0].embedding_provider or self.embedding_provider
        batch_model = chunks[0].embedding_model or self.embedding_model
        batch_dims = chunks[0].embedding_dimensions or int(dense_vectors.shape[1])

        self.validate_collection_embedding_compatibility(
            expected_provider=batch_provider,
            expected_model=batch_model,
            expected_dimensions=batch_dims,
        )

        ids: List[str] = []
        embeddings: List[List[float]] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for i, chunk in enumerate(chunks):
            chunk_provider = chunk.embedding_provider or batch_provider
            chunk_model = chunk.embedding_model or batch_model
            chunk_dims = chunk.embedding_dimensions or batch_dims
            if chunk_provider != batch_provider or chunk_dims != batch_dims:
                raise EmbeddingProviderMismatchError(
                    "Cannot mix chunks from different embedding providers or dimensions in one upsert."
                )

            point_uuid = str(uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{chunk.course_id}_{chunk.document_id}_{chunk.chunk_id}_v{version}",
            ))

            metadata: Dict[str, Any] = {
                "course_id": str(chunk.course_id),
                "document_id": str(chunk.document_id),
                "document_version": int(version),
                "is_active": True,
                "is_pasted": bool(getattr(chunk, "is_pasted", False)),
                "embedding_provider": str(chunk_provider),
                "embedding_model": str(chunk_model),
                "embedding_dimensions": int(chunk_dims),
                "filename": str(chunk.filename),
                "chunk_id": str(chunk.chunk_id),
                "section_heading": str(chunk.section_heading) if chunk.section_heading is not None else "",
                "chunk_index": int(chunk.chunk_index),
                "document_hash": str(chunk.document_hash),
                "token_count": int(chunk.token_count),
                "char_count": int(chunk.char_count),
            }
            if chunk.page_number is not None:
                metadata["page_number"] = int(chunk.page_number)

            ids.append(point_uuid)
            embeddings.append(dense_vectors[i].tolist())
            documents.append(chunk.chunk_text)
            metadatas.append(metadata)

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(ids)

    def _delete_by_where(self, where_filter: Dict[str, Any]) -> int:
        """Safely delete matching ChromaDB records by resolving IDs first."""
        res = self.collection.get(where=where_filter, include=[])
        ids = res.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def prune_previous_versions(self, course_id: str, document_id: str, active_version: int) -> int:
        """Delete older versions of a document only after confirming active_version is indexed."""
        self._delete_by_where(
            {
                "$and": [
                    {"course_id": course_id},
                    {"document_id": document_id},
                    {"document_version": {"$lt": active_version}},
                ]
            }
        )
        logger.info(
            f"Pruned versions < {active_version} for document '{document_id}' in course '{course_id}'."
        )
        return active_version

    def prune_other_course_documents(self, course_id: str, active_document_id: str) -> None:
        """Delete stale documents from a course only after the replacement document is verified."""
        self._delete_by_where(
            {
                "$and": [
                    {"course_id": course_id},
                    {"document_id": {"$ne": active_document_id}},
                ]
            }
        )
        logger.info(
            f"Pruned stale documents (document_id != '{active_document_id}') for course '{course_id}'."
        )

    def delete_document_version(self, course_id: str, document_id: str, version: int) -> None:
        """Remove a specific unverified document version without touching prior versions."""
        self._delete_by_where(
            {
                "$and": [
                    {"course_id": course_id},
                    {"document_id": document_id},
                    {"document_version": int(version)},
                ]
            }
        )

    def verify_version_indexed(
        self, course_id: str, document_id: str, version: int, expected_count: int
    ) -> bool:
        """Verify that newly upserted version exists with the expected chunk count."""
        if expected_count <= 0:
            return False
        res = self.collection.get(
            where={
                "$and": [
                    {"course_id": course_id},
                    {"document_id": document_id},
                    {"document_version": int(version)},
                    {"is_active": True},
                ]
            },
            include=[],
        )
        return len(res.get("ids") or []) >= expected_count
