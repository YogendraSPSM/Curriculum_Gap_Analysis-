"""Unified RAG pipeline coordinator for Atlas Project 8.

Coordinates document ingestion, chunking, embedding, indexing,
standards parsing, and standard-to-course hybrid retrieval.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import config
from rag.chunker import CourseChunker, CourseChunk
from rag.document_utils import ExtractedDocument, extract_document_content, compute_sha256
from rag.embeddings import get_embedding_engine
from rag.indexer import CourseIndexer, EmbeddingProviderMismatchError
from rag.retriever import AtlasCourseRetriever
from rag.standards_parser import StandardRecord, StandardsParseResult, parse_standards_file, save_active_standards
from rag.guardrails import (
    GuardrailResult,
    validate_course_input,
    validate_standards_input,
    filter_and_validate_retrieval
)

logger = logging.getLogger(__name__)


def _validate_embedding_engine(engine: Any) -> tuple[str, str, int]:
    """Validate that an embedding engine explicitly declares Bedrock Titan V2 metadata."""
    provider_name = getattr(engine, "provider_name", None)
    if provider_name != "bedrock":
        raise EmbeddingProviderMismatchError(
            f"Unsupported or missing embedding engine provider_name={provider_name!r}; "
            "only 'bedrock' (Amazon Titan Text Embeddings V2) is supported."
        )

    model_name = getattr(engine, "model_name", None)
    if not isinstance(model_name, str) or not model_name.strip():
        raise EmbeddingProviderMismatchError(
            "Embedding engine must explicitly declare a non-empty 'model_name' (e.g. 'amazon.titan-embed-text-v2:0')."
        )

    dimensions = getattr(engine, "dimensions", None)
    if dimensions is None or isinstance(dimensions, bool):
        raise EmbeddingProviderMismatchError(
            "Embedding engine must explicitly declare integer 'dimensions'."
        )
    dims_int = int(dimensions)
    if dims_int not in config.SUPPORTED_TITAN_DIMENSIONS:
        raise EmbeddingProviderMismatchError(
            f"Unsupported Titan V2 embedding dimensions {dims_int}; "
            f"supported values: {config.SUPPORTED_TITAN_DIMENSIONS}."
        )

    if not callable(getattr(engine, "encode_corpus", None)) or not callable(getattr(engine, "encode_queries", None)):
        raise EmbeddingProviderMismatchError(
            "Embedding engine must implement callable encode_corpus() and encode_queries()."
        )

    return provider_name, model_name.strip(), dims_int


class AtlasRAGPipeline:
    """End-to-end coordinator for Phase 1 RAG pipeline."""

    def __init__(
        self,
        chroma_path: Optional[str] = None,
        embedding_engine: Optional[Any] = None,
        indexer: Optional[CourseIndexer] = None,
        embedding_provider: Optional[str] = None,
        collection_name: Optional[str] = None,
        qdrant_path: Optional[str] = None,
    ):
        self.chroma_path = str(chroma_path or qdrant_path or config.CHROMA_DIR)
        self.embedding_engine = embedding_engine or get_embedding_engine(provider=embedding_provider)

        provider_name, model_name, dimensions = _validate_embedding_engine(self.embedding_engine)
        self._embedding_provider = provider_name
        self._embedding_model = model_name
        self._embedding_dimensions = dimensions

        if indexer is not None:
            if indexer.vector_dim != dimensions:
                raise EmbeddingProviderMismatchError(
                    f"Provided CourseIndexer vector_dim={indexer.vector_dim} does not match "
                    f"embedding engine dimensions={dimensions}."
                )
            if indexer.embedding_provider != provider_name:
                raise EmbeddingProviderMismatchError(
                    f"Provided CourseIndexer embedding_provider='{indexer.embedding_provider}' "
                    f"does not match embedding engine provider='{provider_name}'."
                )
            if indexer.embedding_model != model_name:
                raise EmbeddingProviderMismatchError(
                    f"Provided CourseIndexer embedding_model='{indexer.embedding_model}' "
                    f"does not match embedding engine model='{model_name}'."
                )
            self.indexer = indexer
        else:
            resolved_collection = collection_name or config.get_chroma_collection_name(
                provider=provider_name,
                dimensions=dimensions,
            )
            self.indexer = CourseIndexer(
                chroma_path=self.chroma_path,
                collection_name=resolved_collection,
                vector_dim=dimensions,
                embedding_provider=provider_name,
                embedding_model=model_name,
            )

        self.chunker = CourseChunker(tokenizer=getattr(self.embedding_engine, "tokenizer", None))

    def close(self):
        """Cleanly close underlying vector store connections."""
        self.indexer.close()

    def index_course_document(
        self,
        source: Union[str, Path],
        course_id: str,
        filename: Optional[str] = None,
        is_pasted: bool = False,
        replace_course_content: bool = True
    ) -> Dict[str, Any]:
        """Ingest, chunk, embed, and safely index a course document.

        Implements SHA-256 deduplication, input guardrails, and safe version-based replacement.
        """
        if not course_id or not str(course_id).strip():
            return {
                "status": "rejected",
                "error": "course_id is required to index course content.",
                "status_code": "MISSING_INPUT",
                "details": {},
                "chunks_indexed": 0
            }
        normalized_course_id = str(course_id).strip()

        # 0. Input Guardrail Validation
        input_val = validate_course_input(source=source, filename=filename, is_pasted=is_pasted)
        if not input_val.is_valid:
            logger.warning(f"Course document rejected by input guardrail: {input_val.error_message}")
            return {
                "status": "rejected",
                "error": input_val.error_message,
                "status_code": input_val.status,
                "details": input_val.details,
                "chunks_indexed": 0
            }

        # 1. Document Extraction & Cleaning
        extracted_doc: ExtractedDocument = extract_document_content(
            source=source,
            course_id=normalized_course_id,
            filename=filename,
            is_pasted=is_pasted
        )

        doc_hash = extracted_doc.document_hash
        doc_id = extracted_doc.document_id

        # 2. Duplicate Detection
        if self.indexer.check_document_hash_exists(normalized_course_id, doc_hash):
            if replace_course_content and self.indexer.has_other_active_documents(normalized_course_id, doc_id):
                self.indexer.prune_other_course_documents(normalized_course_id, doc_id)
            logger.info(
                f"Document '{extracted_doc.filename}' (hash: {doc_hash[:8]}) "
                f"already indexed for course '{normalized_course_id}'. Skipping embedding generation."
            )
            return {
                "status": "skipped",
                "reason": "duplicate_hash",
                "document_id": doc_id,
                "document_hash": doc_hash,
                "chunks_indexed": 0
            }

        # 3. Determine new version
        latest_ver = self.indexer.get_latest_document_version(normalized_course_id, doc_id)
        new_version = latest_ver + 1

        # 4. Token-aware Chunking
        chunks: List[CourseChunk] = self.chunker.chunk_document(extracted_doc)
        if not chunks:
            logger.warning(f"No valid chunks extracted from document: {extracted_doc.filename}")
            return {
                "status": "warning",
                "reason": "no_chunks_extracted",
                "document_id": doc_id,
                "chunks_indexed": 0
            }

        # 5. Embedding Generation (Passages / Corpus)
        provider_name, model_name, dimensions = _validate_embedding_engine(self.embedding_engine)
        for chunk in chunks:
            chunk.embedding_provider = provider_name
            chunk.embedding_model = model_name
            chunk.embedding_dimensions = dimensions

        chunk_texts = [c.chunk_text for c in chunks]
        dense_vecs, sparse_vecs = self.embedding_engine.encode_corpus(chunk_texts)

        # 6. Upsert New Version First
        points_upserted = self.indexer.upsert_chunks(
            chunks=chunks,
            dense_vectors=dense_vecs,
            sparse_vectors=sparse_vecs,
            version=new_version
        )

        # 7. Verify Indexing Confirmation
        is_verified = self.indexer.verify_version_indexed(
            course_id=normalized_course_id,
            document_id=doc_id,
            version=new_version,
            expected_count=len(chunks)
        )

        if not is_verified:
            try:
                self.indexer.delete_document_version(
                    course_id=normalized_course_id,
                    document_id=doc_id,
                    version=new_version
                )
            except Exception:
                pass
            raise RuntimeError(
                f"Verification failed for document '{doc_id}' version {new_version}. "
                "Points were not indexed as expected."
            )

        # 8. Prune previous versions / stale course documents only after confirmed indexing
        if latest_ver > 0:
            self.indexer.prune_previous_versions(
                course_id=normalized_course_id,
                document_id=doc_id,
                active_version=new_version
            )
        if replace_course_content:
            self.indexer.prune_other_course_documents(
                course_id=normalized_course_id,
                active_document_id=doc_id
            )

        total_pages = (
            None
            if all(p.page_number is None for p in extracted_doc.pages)
            else len(extracted_doc.pages)
        )
        return {
            "status": "success",
            "document_id": doc_id,
            "document_version": new_version,
            "document_hash": doc_hash,
            "filename": extracted_doc.filename,
            "chunks_indexed": points_upserted,
            "total_pages": total_pages,
        }

    def parse_standards(
        self,
        source: Union[str, Path],
        filename: Optional[str] = None,
        is_pasted: bool = False
    ) -> StandardsParseResult:
        """Parse a standards framework document into structured records.

        Upon successful parsing, saves the parsed records to
        data/processed/active_standards.json with a SHA-256 source hash
        for cache invalidation.
        """
        return parse_standards_file(
            source=source,
            filename=filename,
            is_pasted=is_pasted,
            save_to_active_cache=True
        )

    def get_retriever(self, course_id: str) -> AtlasCourseRetriever:
        """Obtain a LangChain-compatible retriever for a specific course."""
        provider_name, model_name, dimensions = _validate_embedding_engine(self.embedding_engine)
        return AtlasCourseRetriever(
            collection=self.indexer.collection,
            chroma_client=self.indexer.client,
            embedding_engine=self.embedding_engine,
            course_id=course_id,
            collection_name=self.indexer.collection_name,
            dense_limit=config.DENSE_CANDIDATE_LIMIT,
            sparse_limit=config.SPARSE_CANDIDATE_LIMIT,
            final_k=config.FINAL_RETRIEVAL_K,
            rrf_k=config.RRF_K,
            expected_embedding_provider=provider_name,
            expected_embedding_model=model_name,
            expected_embedding_dimensions=dimensions,
        )

    def retrieve_for_standard(
        self,
        standard: StandardRecord,
        course_id: str,
        top_k: int = config.FINAL_RETRIEVAL_K
    ) -> List[Dict[str, Any]]:
        """Retrieve supporting course evidence chunks for an individual standard.

        Constructs a deterministic query string preserving standard ID (if any),
        title, description, and boundary statement.
        """
        query_parts = []
        if standard.standard_id:
            query_parts.append(f"{standard.standard_id}:")
        if standard.title:
            query_parts.append(standard.title)
        query_parts.append(f"- {standard.description}")
        if standard.boundary_statement:
            query_parts.append(f"(Boundary: {standard.boundary_statement})")

        query_text = " ".join(query_parts).strip()
        retriever = self.get_retriever(course_id=course_id)
        return retriever.hybrid_search(query=query_text, top_k=top_k)

    def retrieve_and_validate_evidence(
        self,
        standard: StandardRecord,
        course_id: str,
        top_k: int = config.FINAL_RETRIEVAL_K,
        dense_threshold: float = config.DENSE_RELEVANCE_THRESHOLD
    ) -> GuardrailResult:
        """Retrieve supporting chunks for a standard and filter via Phase 2 guardrails.

        Returns a structured GuardrailResult. If no candidate chunks satisfy relevance
        (dense similarity >= dense_threshold or exact keyword match with sparse score > 0),
        status is set to NO_RELEVANT_EVIDENCE_FOUND.
        """
        raw_candidates = self.retrieve_for_standard(standard=standard, course_id=course_id, top_k=top_k)
        query_text = f"{standard.standard_id or ''} {standard.title or ''} {standard.description}".strip()
        return filter_and_validate_retrieval(
            candidates=raw_candidates,
            query=query_text,
            standard=standard,
            dense_threshold=dense_threshold,
            expected_course_id=course_id
        )


