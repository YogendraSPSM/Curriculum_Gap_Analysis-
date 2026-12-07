"""Comprehensive test suite for Atlas Project 8 - Phase 1 RAG Pipeline.

Tests:
1. Document Extraction & Cleaning (PyMuPDF, page-relative header/footer, scanned detection)
2. Standards Parser (IDs, optional standard_id, internal record_id, validation)
3. Chunking (approx 750 tokens, 150 overlap, heading propagation, noise filtering)
4. Embeddings (Sparse index ascending sort, dimensions, native methods)
5. Qdrant Storage (Persistence after reopen, safe versioned replacement, hash deduplication)
6. Hybrid Retrieval (RRF 1-based ranks, metadata filtering, LangChain Document output)
"""

import io
import json
import os
import shutil
import tempfile
from unittest.mock import MagicMock
import pytest
import numpy as np
import pymupdf  # Modern PyMuPDF import

import config

from rag.document_utils import (
    extract_document_content,
    ScannedDocumentException,
    PageContent,
    ExtractedDocument,
    compute_sha256,
    normalize_whitespace
)
from rag.standards_parser import (
    parse_standards_file,
    StandardRecord,
    StandardsParseResult,
    _extract_standard_id,
    _generate_record_id
)
from rag.chunker import CourseChunker, CourseChunk, _is_meaningless_noise
from rag.bedrock_embeddings import BedrockEmbeddingProvider
from rag.indexer import CourseIndexer
from rag.retriever import compute_rrf_scores, AtlasCourseRetriever


# =====================================================================
# Group 1: Document Extraction Tests
# =====================================================================

def test_extract_pasted_text():
    raw = "   Paragraph 1 content.\n\n\n\nParagraph 2 with   extra   spaces.   "
    doc = extract_document_content(
        source=raw,
        course_id="c1",
        filename="test_pasted.txt",
        is_pasted=True
    )
    assert doc.is_pasted is True
    assert doc.course_id == "c1"
    assert len(doc.pages) == 1
    assert doc.pages[0].page_number == 1
    assert "Paragraph 1 content." in doc.pages[0].text
    assert "Paragraph 2 with extra spaces." in doc.pages[0].text
    assert len(doc.document_hash) == 64


def test_pdf_extraction_and_page_relative_headers(tmp_path):
    # Create a 3-page synthetic PDF with running headers at y0=20 (rel_y < 0.08)
    pdf_file = tmp_path / "sample_course.pdf"
    doc = pymupdf.open()

    for p in range(3):
        page = doc.new_page(width=612, height=792)
        # Running header near top margin (rel_y = 25/792 = 0.0315 <= 0.08)
        page.insert_text(pymupdf.Point(50, 25), "Introduction to CS 101 - Course Syllabus", fontsize=9)
        # Substantive body text
        page.insert_text(
            pymupdf.Point(50, 150),
            f"Chapter {p+1}: Core Algorithms and Control Flow.\n"
            "This section introduces fundamental sequence constructs and loops.",
            fontsize=12
        )
        # Running footer near bottom margin (rel_y = 750/792 = 0.947 >= 0.92)
        page.insert_text(pymupdf.Point(300, 750), f"Page {p+1}", fontsize=9)

    doc.save(str(pdf_file))
    doc.close()

    extracted = extract_document_content(source=pdf_file, course_id="course_cs")
    assert len(extracted.pages) == 3
    assert extracted.pages[0].page_number == 1
    assert extracted.pages[1].page_number == 2
    assert extracted.pages[2].page_number == 3

    # Body text preserved
    for page in extracted.pages:
        assert "Core Algorithms" in page.text

    # Repeated running header should be removed from page text
    assert "Course Syllabus" not in extracted.pages[0].text


def test_scanned_pdf_detection(tmp_path):
    # Create a synthetic PDF with an image and no text
    scanned_file = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    # Insert a minimal 1x1 pixmap image
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), 1)
    page.insert_image(pymupdf.Rect(50, 50, 200, 200), pixmap=pix)
    doc.save(str(scanned_file))
    doc.close()

    with pytest.raises(ScannedDocumentException) as exc_info:
        extract_document_content(source=scanned_file, course_id="course_scan")
    assert "OCR is required" in str(exc_info.value)


# =====================================================================
# Group 2: Standards Parser Tests
# =====================================================================

def test_parse_standard_with_official_id():
    text = """
    Standard ID: 1B-AP-10
    Title: Variables and Expressions
    Description: Model the way programs store and manipulate data using variables.
    Boundary Statement: Limited to numbers and strings.
    """
    res = parse_standards_file(source=text, is_pasted=True)
    assert res.total_parsed == 1
    std = res.standards[0]
    assert std.standard_id == "1B-AP-10"
    assert std.title == "Variables and Expressions"
    assert "manipulate data using variables" in std.description
    assert std.boundary_statement == "Limited to numbers and strings."
    assert std.record_id.startswith("rec_")


def test_parse_standard_without_official_id():
    # Framework with no official standard_id (e.g., custom competency)
    text = """
    Concept: Computational Thinking
    Subconcept: Abstraction
    Description: Decompose complex engineering tasks into modular components and functions.
    Clarification Statement: Focus on functional modularity and single responsibility.
    """
    res = parse_standards_file(source=text, is_pasted=True)
    assert res.total_parsed == 1
    std = res.standards[0]
    # standard_id must be None (do not invent fake IDs)
    assert std.standard_id is None
    assert std.record_id.startswith("rec_")
    assert std.concept == "Computational Thinking"
    assert std.subconcept == "Abstraction"
    assert "Decompose complex engineering tasks" in std.description
    assert "single responsibility" in std.boundary_statement


# =====================================================================
# Group 3: Chunking & Noise Filtering Tests
# =====================================================================

def test_noise_filtering_logic():
    assert _is_meaningless_noise("") is True
    assert _is_meaningless_noise("   ") is True
    assert _is_meaningless_noise("12") is True
    assert _is_meaningless_noise("- 4 -") is True
    assert _is_meaningless_noise("-------------------") is True
    assert _is_meaningless_noise("...") is True

    # Legitimate short content must NOT be discarded
    assert _is_meaningless_noise("PI = 3.14159") is False
    assert _is_meaningless_noise("a = b + c") is False
    assert _is_meaningless_noise("Definition of Loop:") is False


def test_chunker_heading_preservation_and_token_bounds():
    doc = ExtractedDocument(
        document_id="doc_test",
        course_id="cs1",
        filename="test.txt",
        document_hash="hash123",
        pages=[
            PageContent(
                page_number=1,
                text="# Chapter 1: Introduction\n\nVariables are named storage locations in memory.",
                headings=["Chapter 1: Introduction"]
            )
        ],
        raw_char_count=100
    )
    chunker = CourseChunker(chunk_size=750, chunk_overlap=150)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 1
    assert chunks[0].section_heading == "Chapter 1: Introduction"
    assert chunks[0].page_number == 1
    assert "Variables are named storage locations" in chunks[0].chunk_text
    assert chunks[0].token_count > 0


# =====================================================================
# Group 4: Embeddings Tests
# =====================================================================

def test_bedrock_sparse_and_dense_vector_shapes():
    mock_client = MagicMock()
    vec = np.zeros(1024, dtype=np.float32)
    vec[0] = 1.0
    payload = json.dumps({"embedding": vec.tolist(), "inputTextTokenCount": 5}).encode("utf-8")
    mock_client.invoke_model.return_value = {"body": io.BytesIO(payload)}

    provider = BedrockEmbeddingProvider(dimensions=1024, client=mock_client)
    dense_vecs, sparse_vecs = provider.encode_corpus(["5.GR.C.4 Measure volume using unit cubes."])
    assert dense_vecs.shape == (1, 1024)
    assert len(sparse_vecs) == 1
    indices, values = sparse_vecs[0]
    assert len(indices) > 0
    assert indices == sorted(indices)
    assert len(indices) == len(values)


# =====================================================================
# Group 5: Qdrant Local Indexing & Persistence Tests
# =====================================================================

def test_qdrant_persistence_and_safe_replacement(tmp_path):
    qdrant_dir = str(tmp_path / "qdrant_test")
    indexer = CourseIndexer(qdrant_path=qdrant_dir, collection_name="test_chunks")

    chunks_v1 = [
        CourseChunk(
            chunk_id="c1",
            document_id="doc_py",
            course_id="course_1",
            filename="python.pdf",
            document_hash="hash_v1",
            chunk_index=0,
            page_number=1,
            section_heading="Intro",
            chunk_text="Python is a dynamic programming language.",
            token_count=10,
            char_count=42
        )
    ]
    dense_v1 = np.ones((1, 1024), dtype=np.float32)
    sparse_v1 = [([10, 20], [1.0, 0.5])]

    # 1. Index Version 1
    upserted = indexer.upsert_chunks(chunks_v1, dense_v1, sparse_v1, version=1)
    assert upserted == 1

    # 2. Test Persistence: Close and reopen indexer
    indexer.close()
    indexer_reopened = CourseIndexer(qdrant_path=qdrant_dir, collection_name="test_chunks")

    assert indexer_reopened.get_latest_document_version("course_1", "doc_py") == 1
    assert indexer_reopened.check_document_hash_exists("course_1", "hash_v1") is True

    # 3. Safe Versioned Replacement: Index Version 2
    chunks_v2 = [
        CourseChunk(
            chunk_id="c1",
            document_id="doc_py",
            course_id="course_1",
            filename="python.pdf",
            document_hash="hash_v2",
            chunk_index=0,
            page_number=1,
            section_heading="Intro",
            chunk_text="Python 3 is a versatile, high-level language.",
            token_count=12,
            char_count=45
        )
    ]
    dense_v2 = np.ones((1, 1024), dtype=np.float32) * 2.0
    sparse_v2 = [([10, 30], [1.2, 0.8])]

    # Upsert V2 first
    indexer_reopened.upsert_chunks(chunks_v2, dense_v2, sparse_v2, version=2)
    # Verify V2 is in store
    assert indexer_reopened.verify_version_indexed("course_1", "doc_py", version=2, expected_count=1) is True

    # Prune V1 only after confirmation
    indexer_reopened.prune_previous_versions("course_1", "doc_py", active_version=2)
    assert indexer_reopened.get_latest_document_version("course_1", "doc_py") == 2

    indexer_reopened.close()


# =====================================================================
# Group 6: Hybrid Retrieval & RRF Algorithm Tests
# =====================================================================

def test_rrf_scoring_one_based():
    # Mock scored points
    class MockScoredPoint:
        def __init__(self, id, score):
            self.id = id
            self.score = score
            self.payload = {"chunk_text": f"text_{id}"}

    dense_candidates = [
        MockScoredPoint("p1", 0.95),  # dense rank 1
        MockScoredPoint("p2", 0.85),  # dense rank 2
        MockScoredPoint("p3", 0.75),  # dense rank 3
    ]
    sparse_candidates = [
        MockScoredPoint("p2", 4.5),   # sparse rank 1
        MockScoredPoint("p1", 3.2),   # sparse rank 2
        MockScoredPoint("p4", 2.1),   # sparse rank 3
    ]

    fused = compute_rrf_scores(dense_candidates, sparse_candidates, k=60)
    assert len(fused) == 4

    # Calculate expected RRF scores:
    # p1: 1/(60+1) + 1/(60+2) = 1/61 + 1/62 = 0.016393 + 0.016129 = 0.032522
    # p2: 1/(60+2) + 1/(60+1) = 0.032522
    # p3: 1/(60+3) = 1/63 = 0.015873
    # p4: 1/(60+3) = 1/63 = 0.015873
    top_ids = [item["point_id"] for item in fused]
    assert set(top_ids[:2]) == {"p1", "p2"}
    assert fused[0]["dense_rank"] in (1, 2)
    assert fused[0]["sparse_rank"] in (1, 2)


def test_bedrock_titan_mocked_and_hybrid_retriever_end_to_end(tmp_path):
    """End-to-end integration test with Bedrock Titan V2 (mocked client) and local ChromaDB."""
    from rag.indexer import CourseIndexer
    from rag.retriever import AtlasCourseRetriever

    mock_client = MagicMock()
    vec = np.zeros(1024, dtype=np.float32)
    vec[0] = 1.0
    payload = json.dumps({"embedding": vec.tolist(), "inputTextTokenCount": 8}).encode("utf-8")
    mock_client.invoke_model.side_effect = lambda **kwargs: {"body": io.BytesIO(payload)}

    engine = BedrockEmbeddingProvider(
        model_id=config.BEDROCK_EMBEDDING_MODEL_ID,
        dimensions=1024,
        client=mock_client,
    )
    # 1. Verify dense dimension is 1024
    dense_vecs, sparse_vecs = engine.encode_corpus(["Python functions promote code reuse and modularity."])
    assert dense_vecs.shape == (1, 1024)
    assert len(sparse_vecs) == 1
    indices, values = sparse_vecs[0]
    assert len(indices) > 0
    # Verify sparse indices are sorted ascending
    assert indices == sorted(indices)

    # 2. Index into a test ChromaDB collection
    chroma_dir = str(tmp_path / "chroma_bedrock_test")
    indexer = CourseIndexer(
        chroma_path=chroma_dir,
        collection_name="real_test_chunks",
        vector_dim=1024,
        embedding_provider="bedrock",
        embedding_model=config.BEDROCK_EMBEDDING_MODEL_ID,
    )

    chunk = CourseChunk(
        chunk_id="chk_001",
        document_id="doc_funcs",
        course_id="cs101",
        filename="functions.py",
        document_hash="dummy_hash_func",
        chunk_index=0,
        page_number=1,
        section_heading="Functions",
        chunk_text="Python functions promote code reuse and modularity.",
        token_count=8,
        char_count=52,
        embedding_provider="bedrock",
        embedding_model=config.BEDROCK_EMBEDDING_MODEL_ID,
        embedding_dimensions=1024,
    )

    indexer.upsert_chunks([chunk], dense_vecs, sparse_vecs, version=1)

    # 3. Retrieve using AtlasCourseRetriever (LangChain BaseRetriever)
    retriever = AtlasCourseRetriever(
        collection=indexer.collection,
        chroma_client=indexer.client,
        embedding_engine=engine,
        course_id="cs101",
        collection_name="real_test_chunks",
        final_k=1,
        expected_embedding_provider="bedrock",
        expected_embedding_model=config.BEDROCK_EMBEDDING_MODEL_ID,
        expected_embedding_dimensions=1024,
    )

    docs = retriever.invoke("reusable modular functions in Python")
    assert len(docs) == 1
    doc = docs[0]
    assert "code reuse" in doc.page_content
    assert doc.metadata["course_id"] == "cs101"
    assert doc.metadata["section_heading"] == "Functions"
    assert doc.metadata["rrf_score"] > 0.0

    indexer.close()

