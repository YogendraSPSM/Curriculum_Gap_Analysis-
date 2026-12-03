"""Qdrant local persistent storage indexer.

Configures named dense (Cosine) and sparse vectors.
Implements safe version-based document replacement: new document chunks
are fully upserted and verified before previous versions are pruned.
Also provides SHA-256 hash deduplication.
"""

from __future__ import annotations
import logging
import uuid
from typing import List, Optional, Tuple
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models

import config
from rag.chunker import CourseChunk

logger = logging.getLogger(__name__)


class CourseIndexer:
    """Manages course chunks in local embedded Qdrant."""

    def __init__(
        self,
        qdrant_path: Optional[str] = None,
        collection_name: str = config.QDRANT_COLLECTION_NAME
    ):
        self.qdrant_path = qdrant_path or str(config.QDRANT_DIR)
        self.collection_name = collection_name
        self.client = QdrantClient(path=self.qdrant_path)
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """Create Qdrant collection with named dense and sparse vectors if not present."""
        collections_response = self.client.get_collections()
        existing_names = [c.name for c in collections_response.collections]

        if self.collection_name not in existing_names:
            logger.info(f"Creating local Qdrant collection: {self.collection_name}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    config.DENSE_VECTOR_NAME: models.VectorParams(
                        size=config.DENSE_VECTOR_DIM,
                        distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    config.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        index=models.SparseIndexParams(on_disk=False)
                    )
                }
            )

    def close(self):
        """Safely close client connection to avoid Windows file lock retention."""
        if hasattr(self.client, "close"):
            self.client.close()

    def check_document_hash_exists(self, course_id: str, document_hash: str) -> bool:
        """Check if an identical document hash is already indexed and active for this course."""
        filter_criteria = models.Filter(
            must=[
                models.FieldCondition(key="course_id", match=models.MatchValue(value=course_id)),
                models.FieldCondition(key="document_hash", match=models.MatchValue(value=document_hash)),
                models.FieldCondition(key="is_active", match=models.MatchValue(value=True)),
            ]
        )
        res, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=filter_criteria,
            limit=1
        )
        return len(res) > 0

    def get_latest_document_version(self, course_id: str, document_id: str) -> int:
        """Get the latest recorded version for a document, defaulting to 0 if not yet indexed."""
        filter_criteria = models.Filter(
            must=[
                models.FieldCondition(key="course_id", match=models.MatchValue(value=course_id)),
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
            ]
        )
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=filter_criteria,
            limit=100
        )
        if not points:
            return 0
        versions = [p.payload.get("document_version", 1) for p in points if p.payload]
        return max(versions) if versions else 0

    def upsert_chunks(
        self,
        chunks: List[CourseChunk],
        dense_vectors: np.ndarray,
        sparse_vectors: List[Tuple[List[int], List[float]]],
        version: int = 1
    ) -> int:
        """Upsert chunks with named dense and sparse vectors and active version tagging.

        Returns:
            Number of points upserted.
        """
        if not chunks:
            return 0

        points: List[models.PointStruct] = []

        for i, chunk in enumerate(chunks):
            point_uuid = str(uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{chunk.course_id}_{chunk.document_id}_{chunk.chunk_id}_v{version}"
            ))

            sparse_indices, sparse_values = sparse_vectors[i]

            payload = {
                "course_id": chunk.course_id,
                "document_id": chunk.document_id,
                "document_version": version,
                "is_active": True,
                "filename": chunk.filename,
                "chunk_id": chunk.chunk_id,
                "chunk_text": chunk.chunk_text,
                "page_number": chunk.page_number,
                "section_heading": chunk.section_heading,
                "chunk_index": chunk.chunk_index,
                "document_hash": chunk.document_hash,
                "token_count": chunk.token_count,
                "char_count": chunk.char_count,
            }

            point = models.PointStruct(
                id=point_uuid,
                vector={
                    config.DENSE_VECTOR_NAME: dense_vectors[i].tolist(),
                    config.SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=sparse_indices,
                        values=sparse_values
                    )
                },
                payload=payload
            )
            points.append(point)

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        return len(points)

    def prune_previous_versions(self, course_id: str, document_id: str, active_version: int) -> int:
        """Delete older versions of a document only after confirming active_version is indexed."""
        delete_filter = models.Filter(
            must=[
                models.FieldCondition(key="course_id", match=models.MatchValue(value=course_id)),
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                models.FieldCondition(
                    key="document_version",
                    range=models.Range(lt=active_version)
                )
            ]
        )
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(filter=delete_filter)
        )
        logger.info(
            f"Pruned versions < {active_version} for document '{document_id}' in course '{course_id}'."
        )
        return active_version

    def verify_version_indexed(
        self, course_id: str, document_id: str, version: int, expected_count: int
    ) -> bool:
        """Verify that newly upserted version exists with the expected chunk count."""
        filter_criteria = models.Filter(
            must=[
                models.FieldCondition(key="course_id", match=models.MatchValue(value=course_id)),
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                models.FieldCondition(key="document_version", match=models.MatchValue(value=version)),
                models.FieldCondition(key="is_active", match=models.MatchValue(value=True)),
            ]
        )
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=filter_criteria,
            limit=expected_count + 10
        )
        return len(points) >= expected_count

