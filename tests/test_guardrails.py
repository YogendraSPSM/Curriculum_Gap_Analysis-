"""Test suite for Atlas Project 8 - Phase 2 Guardrails and Validation Layer.

Covers the 8 mandated Phase 2 validation scenarios:
1. Valid course and standards inputs should pass.
2. Empty or invalid inputs should be rejected.
3. Unreadable or scanned PDFs should produce clear errors without crashing.
4. Relevant keyword retrieval should pass.
5. Relevant semantic retrieval should pass.
6. Unrelated retrieval (e.g. photosynthesis against programming course) should return NO_RELEVANT_EVIDENCE_FOUND.
7. Exact standard ID and keyword matching should not be incorrectly rejected (fallback when dense is borderline).
8. Missing or invalid evidence provenance should be detected.
"""

import pytest
from pathlib import Path
import pymupdf

import config
from rag.guardrails import (
    GuardrailResult,
    validate_course_input,
    validate_standards_input,
    validate_comparison_scope,
    validate_evidence_provenance,
    filter_and_validate_retrieval
)
from rag.standards_parser import StandardRecord, StandardsParseResult


# ============================================================================
# Scenario 1: Valid Course and Standards Inputs Pass
# ============================================================================

def test_valid_course_and_standards_inputs_pass(tmp_path):
    # Valid pasted course text
    course_text = "Unit 1: Introduction to Python syntax, loops, and conditional branching."
    course_res = validate_course_input(course_text, is_pasted=True)
    assert course_res.is_valid is True
    assert course_res.status == "PASSED"

    # Valid file-based course input
    valid_file = tmp_path / "valid_curriculum.txt"
    valid_file.write_text("Chapter 1: Algorithm design and pseudocode.", encoding="utf-8")
    file_res = validate_course_input(valid_file, is_pasted=False)
    assert file_res.is_valid is True
    assert file_res.status == "PASSED"

    # Valid standards input
    records = [
        StandardRecord(
            record_id="rec_001",
            standard_id="E5-PRO-VD-06",
            title="Variables",
            description="Use variables to store, compare, and modify data within a program.",
            source_document="csta_grade5_standards.pdf",
            source_page=10,
            raw_text="E5-PRO-VD-06: Use variables..."
        )
    ]
    std_res = validate_standards_input(records)
    assert std_res.is_valid is True
    assert std_res.status == "PASSED"

    # Valid scope
    scope_res = validate_comparison_scope(course_id="cs101", standards=records)
    assert scope_res.is_valid is True
    assert scope_res.status == "PASSED"


# ============================================================================
# Scenario 2: Empty or Invalid Inputs Rejected
# ============================================================================

def test_empty_or_invalid_inputs_rejected(tmp_path):
    # 1. Null / None input
    res_none = validate_course_input(None)
    assert res_none.is_valid is False
    assert res_none.status == "REJECTED"

    # 2. Empty string / whitespace
    res_empty_pasted = validate_course_input("   \n\t  ", is_pasted=True)
    assert res_empty_pasted.is_valid is False
    assert "cannot be empty" in res_empty_pasted.error_message

    # 3. Non-existent file
    res_missing = validate_course_input(tmp_path / "non_existent.pdf", is_pasted=False)
    assert res_missing.is_valid is False
    assert "not found" in res_missing.error_message

    # 4. Zero-byte file
    empty_file = tmp_path / "empty_doc.txt"
    empty_file.write_text("", encoding="utf-8")
    res_zero = validate_course_input(empty_file, is_pasted=False)
    assert res_zero.is_valid is False
    assert "empty (0 bytes)" in res_zero.error_message

    # 5. Unsupported file format
    bad_ext_file = tmp_path / "archive.zip"
    bad_ext_file.write_bytes(b"PK00fakezip")
    res_ext = validate_course_input(bad_ext_file, is_pasted=False)
    assert res_ext.is_valid is False
    assert "Unsupported file format" in res_ext.error_message

    # 6. Standards with empty description
    bad_records = [
        StandardRecord(
            record_id="rec_bad",
            standard_id="STD-01",
            title="Bad Standard",
            description="",  # Empty description
            source_document="standards.txt",
            source_page=1,
            raw_text="STD-01"
        )
    ]
    res_std = validate_standards_input(bad_records)
    assert res_std.is_valid is False
    assert "empty description" in res_std.error_message

    # 7. Out-of-scope action
    res_scope = validate_comparison_scope(course_id="cs1", standards=[], requested_action="general_chat_agent")
    assert res_scope.is_valid is False
    assert res_scope.status == "OUT_OF_SCOPE"


# ============================================================================
# Scenario 3: Unreadable or Scanned PDFs Handled Gracefully
# ============================================================================

def test_scanned_pdf_error_handling(tmp_path):
    # Create synthetic image-only scanned PDF (no extractable text)
    scanned_file = tmp_path / "scanned_handout.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), 1)
    page.insert_image(pymupdf.Rect(50, 50, 200, 200), pixmap=pix)
    doc.save(str(scanned_file))
    doc.close()

    res = validate_course_input(scanned_file, is_pasted=False)
    assert res.is_valid is False
    assert res.status == "SCANNED_DOCUMENT_ERROR"
    assert "OCR is required" in res.error_message


# ============================================================================
# Scenario 4: Relevant Keyword Retrieval Passes
# ============================================================================

def test_relevant_keyword_retrieval_passes():
    # Observed Phase 1 keyword query: dense_score = 0.7623
    candidates = [
        {
            "point_id": "pt_001",
            "dense_score": 0.7623,
            "dense_rank": 1,
            "sparse_score": 1.25,
            "sparse_rank": 1,
            "rrf_score": 0.03279,
            "payload": {
                "course_id": "cs101",
                "document_id": "doc_py",
                "document_version": 1,
                "filename": "python_course.pdf",
                "chunk_id": "doc_py_c001",
                "page_number": 1,
                "section_heading": "Unit 1: Programming Fundamentals",
                "chunk_text": "In programming, variables serve as named containers for storing and modifying values during program execution."
            }
        }
    ]

    query = "E5-PRO-VD-06: Use variables to store, compare, and modify data within a program"
    res = filter_and_validate_retrieval(candidates=candidates, query=query, dense_threshold=0.40)
    assert res.is_valid is True
    assert res.status == "PASSED"
    assert len(res.data) == 1
    top = res.data[0]
    assert top["is_relevant"] is True
    assert "dense_semantic_match" in top["relevance_reason"]
    assert top["coverage_proof"] is False  # Non-proof invariant


# ============================================================================
# Scenario 5: Relevant Semantic Retrieval Passes
# ============================================================================

def test_relevant_semantic_retrieval_passes():
    # Observed Phase 1 semantic query: dense_score = 0.7410
    candidates = [
        {
            "point_id": "pt_002",
            "dense_score": 0.7410,
            "dense_rank": 1,
            "sparse_score": 0.85,
            "sparse_rank": 1,
            "rrf_score": 0.03279,
            "payload": {
                "course_id": "cs101",
                "document_id": "doc_debug",
                "document_version": 1,
                "filename": "debugging_guide.pdf",
                "chunk_id": "doc_debug_c002",
                "page_number": 3,
                "section_heading": "Unit 2: Code Quality",
                "chunk_text": "Debugging is the iterative process of finding and resolving defects in code. Programmers hand-trace variable values line by line."
            }
        }
    ]

    query = "Systematic debugging and tracking variable values to find and fix errors in software"
    res = filter_and_validate_retrieval(candidates=candidates, query=query, dense_threshold=0.40)
    assert res.is_valid is True
    assert res.status == "PASSED"
    assert len(res.data) == 1
    assert res.data[0]["dense_score"] == 0.7410
    assert res.data[0]["is_relevant"] is True


# ============================================================================
# Scenario 6: Unrelated Retrieval Returns NO_RELEVANT_EVIDENCE_FOUND
# ============================================================================

def test_unrelated_retrieval_returns_no_relevant_evidence_found():
    # Observed Phase 1 unrelated query (photosynthesis):
    # dense_score = 0.2921–0.3268 (< 0.40), but had incidental sparse_rank = 1!
    candidates = [
        {
            "point_id": "pt_unrelated_1",
            "dense_score": 0.2921,
            "dense_rank": 2,
            "sparse_score": 0.04,
            "sparse_rank": 1,  # Sparse rank 1 alone must NOT prove relevance
            "rrf_score": 0.03252,
            "payload": {
                "course_id": "cs101",
                "document_id": "doc_py",
                "document_version": 1,
                "filename": "python_course.pdf",
                "chunk_id": "doc_py_c002",
                "page_number": 2,
                "section_heading": "Program Control",
                "chunk_text": "Programs execute instructions in a predetermined sequence unless altered by control flow structures."
            }
        },
        {
            "point_id": "pt_unrelated_2",
            "dense_score": 0.3268,
            "dense_rank": 1,
            "sparse_score": 0.02,
            "sparse_rank": 3,
            "rrf_score": 0.03227,
            "payload": {
                "course_id": "cs101",
                "document_id": "doc_net",
                "document_version": 1,
                "filename": "networks.pdf",
                "chunk_id": "doc_net_c001",
                "page_number": 5,
                "section_heading": "Networking",
                "chunk_text": "Computer networks connect devices to share information and resources via routers and switches."
            }
        }
    ]

    query = "Photosynthesis and cellular energy production in green plant chloroplasts"
    res = filter_and_validate_retrieval(candidates=candidates, query=query, dense_threshold=0.40)
    assert res.is_valid is True
    assert res.status == config.EVIDENCE_NO_MATCH_SENTINEL
    assert res.data == []
    assert res.details["accepted_count"] == 0
    assert res.details["evaluated_count"] == 2


# ============================================================================
# Scenario 7: Exact Standard ID and Keyword Matching Preserved
# ============================================================================

def test_exact_standard_id_and_keyword_match_preserved():
    # Borderline dense score (0.36 < 0.40), but chunk contains exact standard ID 'E5-PRO-VD-06'
    # and has a positive sparse score. Must NOT be discarded!
    candidates = [
        {
            "point_id": "pt_borderline",
            "dense_score": 0.3600,  # Below 0.40 threshold
            "dense_rank": 1,
            "sparse_score": 0.45,   # Positive sparse match
            "sparse_rank": 1,
            "rrf_score": 0.03279,
            "payload": {
                "course_id": "cs101",
                "document_id": "doc_syllabus",
                "document_version": 1,
                "filename": "cs_syllabus.pdf",
                "chunk_id": "doc_syl_c001",
                "page_number": 2,
                "section_heading": "Course Standards Alignment",
                "chunk_text": "This course explicitly covers CSTA standard E5-PRO-VD-06 through lab exercises and projects."
            }
        }
    ]

    std = StandardRecord(
        record_id="rec_e5_pro",
        standard_id="E5-PRO-VD-06",
        title="Variables",
        description="Use variables to store, compare, and modify data.",
        source_document="standards.pdf",
        source_page=10,
        raw_text="E5-PRO-VD-06"
    )

    query = "E5-PRO-VD-06: Use variables to store, compare, and modify data"
    res = filter_and_validate_retrieval(candidates=candidates, query=query, standard=std, dense_threshold=0.40)
    assert res.is_valid is True
    assert res.status == "PASSED"
    assert len(res.data) == 1
    assert res.data[0]["is_relevant"] is True
    assert "exact_standard_id_match" in res.data[0]["relevance_reason"]


# ============================================================================
# Scenario 8: Missing or Invalid Evidence Provenance Detected
# ============================================================================

def test_missing_or_invalid_evidence_provenance_detected():
    # 1. Missing document_version
    candidate_no_ver = {
        "payload": {
            "course_id": "cs101",
            "document_id": "doc_01",
            "document_version": None,  # Missing version!
            "filename": "python.pdf",
            "page_number": 1,
            "chunk_id": "c1",
            "chunk_text": "Valid text with more than twenty-five characters."
        }
    }
    is_valid, err = validate_evidence_provenance(candidate_no_ver)
    assert is_valid is False
    assert "document_version" in err

    # 2. Missing genuine page number for PDF evidence
    candidate_no_page = {
        "payload": {
            "course_id": "cs101",
            "document_id": "doc_01",
            "document_version": 1,
            "filename": "python.pdf",
            "page_number": None,  # PDFs require page_number >= 1
            "chunk_id": "c1",
            "chunk_text": "Valid text with more than twenty-five characters."
        }
    }
    is_valid, err = validate_evidence_provenance(candidate_no_page)
    assert is_valid is False
    assert "genuine 1-indexed page number" in err

    # 3. Pasted text preservation (page_number = None or 1 is accepted, does not require fake PDF page)
    candidate_pasted = {
        "payload": {
            "course_id": "cs101",
            "document_id": "doc_01",
            "document_version": 1,
            "filename": "pasted_text_abc.txt",
            "page_number": 1,
            "chunk_id": "c1",
            "chunk_text": "Pasted text with more than twenty-five characters length.",
            "is_pasted": True
        }
    }
    is_valid, err = validate_evidence_provenance(candidate_pasted)
    assert is_valid is True
    assert err is None

    # 4. Filter discarding corrupted candidate
    res = filter_and_validate_retrieval(
        candidates=[candidate_no_ver],
        query="python basics",
        dense_threshold=0.40
    )
    # Since candidate had corrupt provenance, it was discarded, leaving 0 accepted candidates
    assert res.status == config.EVIDENCE_NO_MATCH_SENTINEL

