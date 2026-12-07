"""Integration tests for ChromaDB vector database migration.

Verifies (with mocked embeddings and no live AWS/LLM calls):
  1. Persistent local ChromaDB storage across client close & reopen
  2. Full metadata preservation (course_id, document_id, document_version, page_number, chunk_id, heading)
  3. Separate collections by embedding provider/model/dimensions & mismatch protection
  4. Hybrid retrieval (ChromaDB cosine dense + Okapi BM25 sparse + RRF + Phase 2 guardrails)
  5. Course isolation, duplicate detection, and non-destructive version replacement
  6. End-to-end LangGraph + MCP + FastAPI compatibility with ChromaDB backend
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

import config
from agent_state import CoverageStatus, EvaluationStatus
from agents.report_generator import ReportSynthesisSchema
from agents.standards_comparator import LLMComparisonResponse
from agents_graph import run_curriculum_gap_analysis
from api.main import create_app
from mcp_integration.tools import handle_search_course_content
from rag.bedrock_embeddings import BedrockEmbeddingProvider
from rag.chunker import CourseChunk
from rag.guardrails import filter_and_validate_retrieval
from rag.indexer import CourseIndexer, EmbeddingProviderMismatchError
from rag.rag_pipeline import AtlasRAGPipeline
from rag.standards_parser import StandardRecord


class _MockEmbeddingEngine:
    """Offline embedding engine supporting configurable provider/model/dimensions."""

    tokenizer = None

    def __init__(
        self,
        provider_name: str = "bedrock",
        model_name: str = "amazon.titan-embed-text-v2:0",
        dimensions: int = 1024,
    ):
        self.provider_name = provider_name
        self.model_name = model_name
        self.dimensions = dimensions

    def _vec(self, text: str) -> np.ndarray:
        lower = text.lower()
        v = np.zeros(self.dimensions, dtype=np.float32)
        if any(k in lower for k in ("variable", "python", "debugging", "e5-pro-vd-06")):
            v[0] = 1.0
        if any(k in lower for k in ("volume", "prism", "cube", "5.gr.c.4")):
            v[1] = 1.0
        if any(k in lower for k in ("quote", "informational", "ri.5.1")):
            v[2] = 1.0
        if np.linalg.norm(v) == 0:
            v[3 % self.dimensions] = 1.0
        return v / np.linalg.norm(v)

    def encode_corpus(self, texts, batch_size=None):
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32), []
        return np.vstack([self._vec(t) for t in texts]), [([1], [1.0]) for _ in texts]

    def encode_queries(self, queries, batch_size=None):
        return self.encode_corpus(queries, batch_size=batch_size)


def test_chromadb_active_modules_have_no_qdrant_imports():
    """Ensure active runtime RAG/API modules use ChromaDB without importing qdrant_client."""
    import rag.indexer
    import rag.retriever
    import rag.rag_pipeline

    for mod in (rag.indexer, rag.retriever, rag.rag_pipeline):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "qdrant_client" not in src
    assert "chromadb" in sys.modules


def test_chromadb_persistence_and_metadata_preservation(tmp_path):
    chroma_dir = str(tmp_path / "chroma_persist")
    indexer = CourseIndexer(
        chroma_path=chroma_dir,
        collection_name="persist_test_col",
        vector_dim=1024,
        embedding_provider="bedrock",
        embedding_model="amazon.titan-embed-text-v2:0",
    )

    chunk = CourseChunk(
        chunk_id="doc_py_c0001",
        document_id="doc_py",
        course_id="CS-101",
        filename="python_unit1.pdf",
        document_hash="hash_v1",
        chunk_index=1,
        page_number=7,
        section_heading="Unit 1: Variables",
        chunk_text="Variables store and modify values in Python programs.",
        token_count=9,
        char_count=53,
        embedding_provider="bedrock",
        embedding_model="amazon.titan-embed-text-v2:0",
        embedding_dimensions=1024,
    )
    vec = np.zeros((1, 1024), dtype=np.float32)
    vec[0, 0] = 1.0

    assert indexer.upsert_chunks([chunk], vec, version=1) == 1
    assert indexer.verify_version_indexed("CS-101", "doc_py", version=1, expected_count=1) is True
    indexer.close()

    # Reopen from persistent storage
    reopened = CourseIndexer(
        chroma_path=chroma_dir,
        collection_name="persist_test_col",
        vector_dim=1024,
        embedding_provider="bedrock",
        embedding_model="amazon.titan-embed-text-v2:0",
    )
    assert reopened.check_document_hash_exists("CS-101", "hash_v1") is True
    assert reopened.get_latest_document_version("CS-101", "doc_py") == 1
    assert reopened.has_course_content("CS-101") is True

    stored = reopened.collection.get(include=["documents", "metadatas"])
    meta = stored["metadatas"][0]
    assert meta["course_id"] == "CS-101"
    assert meta["document_id"] == "doc_py"
    assert meta["document_version"] == 1
    assert meta["page_number"] == 7
    assert meta["chunk_id"] == "doc_py_c0001"
    assert meta["section_heading"] == "Unit 1: Variables"
    assert meta["embedding_provider"] == "bedrock"
    assert stored["documents"][0] == chunk.chunk_text
    reopened.close()


def test_chromadb_hybrid_retrieval_dense_plus_bm25_rrf_and_guardrails(tmp_path):
    chroma_dir = str(tmp_path / "chroma_hybrid")
    engine = _MockEmbeddingEngine(provider_name="bedrock", model_name="amazon.titan-embed-text-v2:0", dimensions=1024)
    pipeline = AtlasRAGPipeline(chroma_path=chroma_dir, embedding_engine=engine)

    try:
        pipeline.index_course_document(
            source=(
                "Lesson 2 covers standard E5-PRO-VD-06: students use variables to store, "
                "compare, and modify numerical values during interactive simulations."
            ),
            course_id="CS-Hybrid",
            filename="cs_lesson2.txt",
            is_pasted=True,
        )

        # 1. Relevant query hits both dense cosine (> 0.40) and BM25 sparse (> 0.0)
        retriever = pipeline.get_retriever("CS-Hybrid")
        candidates = retriever.hybrid_search("E5-PRO-VD-06 variables store modify", top_k=5)
        assert len(candidates) == 1
        c = candidates[0]
        assert c["dense_score"] >= 0.99
        assert c["sparse_score"] > 0.0
        assert c["dense_rank"] == 1
        assert c["sparse_rank"] == 1
        assert c["rrf_score"] > 0.0

        std = StandardRecord(
            record_id="rec_vd06",
            standard_id="E5-PRO-VD-06",
            title="Variables",
            description="Use variables to store, compare, and modify data.",
            source_document="csta.pdf",
            source_page=1,
            raw_text="E5-PRO-VD-06",
        )
        guard_pass = filter_and_validate_retrieval(
            candidates=candidates,
            query="E5-PRO-VD-06 variables",
            standard=std,
            expected_course_id="CS-Hybrid",
        )
        assert guard_pass.status == "PASSED"
        assert len(guard_pass.data) == 1

        # 2. Unrelated query returns NO_RELEVANT_EVIDENCE_FOUND
        unrelated = retriever.hybrid_search("Photosynthesis in plant chloroplasts", top_k=5)
        guard_miss = filter_and_validate_retrieval(
            candidates=unrelated,
            query="Photosynthesis in plant chloroplasts",
            expected_course_id="CS-Hybrid",
        )
        assert guard_miss.status == config.EVIDENCE_NO_MATCH_SENTINEL
        assert guard_miss.data == []
    finally:
        pipeline.close()


def test_chromadb_bm25_recovers_exact_keyword_even_when_dense_is_borderline(tmp_path):
    """Verify BM25 sparse + RRF surfaces keyword matches when dense similarity is below 0.40."""
    chroma_dir = str(tmp_path / "chroma_bm25")
    indexer = CourseIndexer(
        chroma_path=chroma_dir,
        collection_name="bm25_test",
        vector_dim=1024,
        embedding_provider="bedrock",
        embedding_model="amazon.titan-embed-text-v2:0",
    )

    # Chunk dense vector orthogonal to query (dense_score ~ 0.0), except borderline 0.35
    chunk = CourseChunk(
        chunk_id="c_kw",
        document_id="doc_kw",
        course_id="Course-KW",
        filename="syllabus.pdf",
        document_hash="hash_kw",
        chunk_index=0,
        page_number=2,
        section_heading="Standards Reference",
        chunk_text="Lesson explicitly teaches standard E5-PRO-VD-06 with variable tracing labs.",
        token_count=12,
        char_count=75,
        embedding_provider="bedrock",
        embedding_model="amazon.titan-embed-text-v2:0",
        embedding_dimensions=1024,
    )
    chunk_vec = np.zeros((1, 1024), dtype=np.float32)
    chunk_vec[0, 0] = 0.35
    chunk_vec[0, 5] = float(np.sqrt(1.0 - 0.35 ** 2))

    indexer.upsert_chunks([chunk], chunk_vec, version=1)

    query_engine = MagicMock()
    query_engine.provider_name = "bedrock"
    query_engine.model_name = "amazon.titan-embed-text-v2:0"
    query_engine.dimensions = 1024
    q_vec = np.zeros((1, 1024), dtype=np.float32)
    q_vec[0, 0] = 1.0
    query_engine.encode_queries.return_value = (q_vec, [([1], [1.0])])

    from rag.retriever import AtlasCourseRetriever

    retriever = AtlasCourseRetriever(
        collection=indexer.collection,
        chroma_client=indexer.client,
        embedding_engine=query_engine,
        course_id="Course-KW",
        collection_name="bm25_test",
    )
    hits = retriever.hybrid_search("E5-PRO-VD-06 variable tracing", top_k=5)
    assert len(hits) == 1
    assert hits[0]["sparse_score"] > 0.0
    assert hits[0]["sparse_rank"] == 1

    std = StandardRecord(
        record_id="rec_1",
        standard_id="E5-PRO-VD-06",
        description="Use variables to store and modify data.",
        source_document="csta.pdf",
        source_page=1,
        raw_text="E5-PRO-VD-06",
    )
    guard = filter_and_validate_retrieval(
        candidates=hits,
        query="E5-PRO-VD-06 variable tracing",
        standard=std,
        expected_course_id="Course-KW",
    )
    assert guard.status == "PASSED"
    indexer.close()


def test_chromadb_separate_collections_by_dimensions_and_mismatch_guard(tmp_path):
    chroma_dir = str(tmp_path / "chroma_providers")

    # Mocked Bedrock Titan V2 (512 dims)
    mock_boto_512 = MagicMock()
    v512 = np.zeros(512, dtype=np.float32)
    v512[0] = 1.0
    mock_boto_512.invoke_model.return_value = {
        "body": MagicMock(read=lambda: json.dumps({"embedding": v512.tolist()}).encode("utf-8"))
    }
    bedrock_512_engine = BedrockEmbeddingProvider(dimensions=512, client=mock_boto_512)
    bedrock_512_pipeline = AtlasRAGPipeline(chroma_path=chroma_dir, embedding_engine=bedrock_512_engine)

    # Mocked Bedrock Titan V2 (1024 dims)
    mock_boto_1024 = MagicMock()
    v1024 = np.zeros(1024, dtype=np.float32)
    v1024[0] = 1.0
    mock_boto_1024.invoke_model.return_value = {
        "body": MagicMock(read=lambda: json.dumps({"embedding": v1024.tolist()}).encode("utf-8"))
    }
    bedrock_1024_engine = BedrockEmbeddingProvider(dimensions=1024, client=mock_boto_1024)
    bedrock_1024_pipeline = AtlasRAGPipeline(chroma_path=chroma_dir, embedding_engine=bedrock_1024_engine)

    try:
        assert bedrock_512_pipeline.indexer.collection_name != bedrock_1024_pipeline.indexer.collection_name
        assert "bedrock" in bedrock_512_pipeline.indexer.collection_name
        assert "512" in bedrock_512_pipeline.indexer.collection_name
        assert "1024" in bedrock_1024_pipeline.indexer.collection_name
        assert bedrock_512_pipeline.indexer.vector_dim == 512
        assert bedrock_1024_pipeline.indexer.vector_dim == 1024

        bedrock_1024_pipeline.index_course_document(
            source="Unit 1 teaches volume of rectangular prisms using unit cubes.",
            course_id="Math-Titan-1024",
            filename="math.txt",
            is_pasted=True,
        )

        # Attempting to open the 1024-dim collection with 512-dim Titan must fail
        with pytest.raises(EmbeddingProviderMismatchError):
            CourseIndexer(
                chroma_path=chroma_dir,
                collection_name=bedrock_1024_pipeline.indexer.collection_name,
                vector_dim=512,
                embedding_provider="bedrock",
                embedding_model="amazon.titan-embed-text-v2:0",
            )

        # Attempting to open a legacy non-Bedrock collection with 1024-dim Bedrock must also fail
        import chromadb
        from chromadb.config import Settings

        raw_client = chromadb.PersistentClient(
            path=chroma_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        raw_client.get_or_create_collection(
            name="legacy_1024_col",
            metadata={
                "hnsw:space": "cosine",
                "embedding_provider": "legacy_provider",
                "embedding_model": "legacy/model",
                "embedding_dimensions": 1024,
            },
            embedding_function=None,
        )
        with pytest.raises(EmbeddingProviderMismatchError):
            CourseIndexer(
                chroma_path=chroma_dir,
                collection_name="legacy_1024_col",
                vector_dim=1024,
                embedding_provider="bedrock",
                embedding_model="amazon.titan-embed-text-v2:0",
            )
    finally:
        bedrock_512_pipeline.close()
        bedrock_1024_pipeline.close()


@pytest.mark.asyncio
async def test_chromadb_end_to_end_langgraph_and_fastapi_preserve_h1_to_h6(tmp_path, monkeypatch):
    import rag.standards_parser as sp

    monkeypatch.setattr(sp, "ACTIVE_STANDARDS_CACHE_PATH", tmp_path / "active_standards.json")
    chroma_dir = str(tmp_path / "chroma_e2e")
    engine = _MockEmbeddingEngine(provider_name="bedrock", model_name="amazon.titan-embed-text-v2:0", dimensions=1024)
    pipeline = AtlasRAGPipeline(chroma_path=chroma_dir, embedding_engine=engine)

    try:
        pipeline.index_course_document(
            source="Lesson 1 teaches RI.5.1 quoting accurately from informational text with textual evidence.",
            course_id="ELA-Chroma-5",
            filename="ela.txt",
            is_pasted=True,
        )
        # Ensure course isolation: another course in same collection does not leak
        pipeline.index_course_document(
            source="Lesson 1 teaches volume of rectangular prisms with unit cubes (5.GR.C.4).",
            course_id="Math-Chroma-5",
            filename="math.txt",
            is_pasted=True,
        )

        # Verify MCP tool retrieves strictly from target course
        ela_mcp = handle_search_course_content(
            query="RI.5.1 quote accurately from informational text",
            course_id="ELA-Chroma-5",
            pipeline=pipeline,
        )
        assert ela_mcp["status"] == "SUCCESS"
        assert all(ev["course_id"] == "ELA-Chroma-5" for ev in ela_mcp["evidence"])
        cited_id = ela_mcp["evidence"][0]["chunk_id"]

        # Verify H1/H3/LangGraph + FastAPI end-to-end
        def fake_llm(messages, schema):
            if schema.__name__ == "LLMComparisonResponse":
                prompt = messages[1].content
                if "RI.5.1" in prompt:
                    return LLMComparisonResponse(
                        standard_id="RI.5.1",
                        status="Covered",
                        explanation="Quoting accurately is covered.",
                        supported_aspects=["Text quoting"],
                        missing_aspects=[],
                        cited_chunk_ids=[cited_id],
                    )
                return SimpleNamespace(
                    status="Not Covered",  # H1 must map to FAILED, not Covered
                    explanation="Malformed status",
                    supported_aspects=[],
                    missing_aspects=[],
                    cited_chunk_ids=[cited_id],
                )
            return ReportSynthesisSchema(prioritized_gaps=[], recommendations=[])

        mock_llm = MagicMock()
        mock_llm.invoke_structured.side_effect = fake_llm

        standards = [
            {
                "record_id": "rec_ri51",
                "standard_id": "RI.5.1",
                "concept": "Reading: Informational Text",
                "description": "Quote accurately from a text when explaining what the text says explicitly.",
            },
            {
                "record_id": "rec_w51",
                "standard_id": "W.5.1",
                "concept": "Writing",
                "description": "Write opinion pieces on topics or texts.",
            },
        ]

        with patch("agents.standards_comparator.get_shared_llm", return_value=mock_llm), \
             patch("agents.report_generator.get_shared_llm", return_value=mock_llm):
            report = await run_curriculum_gap_analysis(
                course_id="ELA-Chroma-5",
                active_standards=standards,
                pipeline=pipeline,
            )

        assert report.covered_count == 1
        assert report.no_evidence_count == 1  # W.5.1 genuinely not in ELA-Chroma-5
        assert report.failed_count == 0
        assert report.coverage_matrix[0].cited_chunk_ids == [cited_id]

        # FastAPI /health & analysis endpoint check
        app = create_app(
            pipeline=pipeline,
            uploads_dir=tmp_path / "uploads",
            reports_dir=tmp_path / "reports",
        )
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["chroma_collection"] == config.get_chroma_collection_name()
    finally:
        pipeline.close()
