"""Tests for Word (.docx) extraction, pasted-text endpoints, and 3-mode frontend integration."""

from __future__ import annotations

import io
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

from docx import Document
from fastapi.testclient import TestClient
import numpy as np
import pytest

import config
from agents.report_generator import ReportSynthesisSchema
from agents.standards_comparator import LLMComparisonResponse
from api.main import create_app
from rag.document_utils import CorruptDocumentException, extract_document_content
from rag.guardrails import validate_course_input, validate_evidence_provenance
from rag.indexer import CourseIndexer
from rag.rag_pipeline import AtlasRAGPipeline
from rag.standards_parser import parse_standards_file


def _build_docx_bytes(
    paragraphs: list[tuple[str, str | None]] | None = None,
    tables: list[list[list[str]]] | None = None,
) -> bytes:
    """Build an in-memory .docx document with optional styled paragraphs and tables."""
    doc = Document()
    for text, style in (paragraphs or []):
        if style:
            doc.add_paragraph(text, style=style)
        else:
            doc.add_paragraph(text)
    for tbl_rows in (tables or []):
        if not tbl_rows:
            continue
        table = doc.add_table(rows=len(tbl_rows), cols=len(tbl_rows[0]))
        for r_idx, row_vals in enumerate(tbl_rows):
            for c_idx, val in enumerate(row_vals):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class _BedrockOfflineEmbeddingEngine:
    """Deterministic Bedrock-compatible offline embedding engine for integration tests."""

    provider_name = "bedrock"
    model_name = config.BEDROCK_EMBEDDING_MODEL_ID
    dimensions = config.DENSE_VECTOR_DIM
    tokenizer = None

    def _encode_one(self, text: str) -> tuple[np.ndarray, tuple[list[int], list[float]]]:
        lower = text.lower()
        vec = np.zeros(config.DENSE_VECTOR_DIM, dtype=np.float32)
        if any(k in lower for k in ("volume", "prism", "cubic", "unit cube", "5.gr.c")):
            vec[0] = 1.0
        if any(k in lower for k in ("quote", "informational", "ri.5.1", "evidence", "text")):
            vec[1] = 1.0
        if np.linalg.norm(vec) == 0:
            vec[2] = 1.0
        vec = vec / np.linalg.norm(vec)

        token_ids = sorted({(abs(hash(w)) % 10000) + 1 for w in lower.split() if len(w) >= 3})
        if not token_ids:
            token_ids = [1]
        return vec, (token_ids, [1.0 for _ in token_ids])

    def encode_corpus(self, texts, batch_size=None):
        dense, sparse = [], []
        for t in texts:
            d, s = self._encode_one(t)
            dense.append(d)
            sparse.append(s)
        return np.vstack(dense), sparse

    def encode_queries(self, queries, batch_size=None):
        return self.encode_corpus(queries, batch_size=batch_size)


@pytest.fixture
def api_client_env(tmp_path, monkeypatch):
    import rag.standards_parser as sp

    monkeypatch.setattr(sp, "ACTIVE_STANDARDS_CACHE_PATH", tmp_path / "processed" / "active_standards.json")
    uploads_dir = tmp_path / "uploads"
    reports_dir = tmp_path / "reports"
    chroma_dir = str(tmp_path / "chroma")

    indexer = CourseIndexer(
        chroma_path=chroma_dir,
        collection_name="docx_pasted_test_col",
        vector_dim=config.DENSE_VECTOR_DIM,
        embedding_provider="bedrock",
        embedding_model=config.BEDROCK_EMBEDDING_MODEL_ID,
    )
    pipeline = AtlasRAGPipeline(
        chroma_path=chroma_dir,
        embedding_engine=_BedrockOfflineEmbeddingEngine(),
        indexer=indexer,
    )
    app = create_app(
        pipeline=pipeline,
        uploads_dir=uploads_dir,
        reports_dir=reports_dir,
    )
    try:
        with TestClient(app) as client:
            yield client, pipeline, uploads_dir, reports_dir
    finally:
        pipeline.close()


def _mock_llm_for_analysis():
    def fake_invoke_structured(messages, schema):
        if schema.__name__ == "LLMComparisonResponse":
            prompt = messages[1].content
            m = re.search(r"RETRIEVED COURSE EVIDENCE:\s*\[([^\]]+)\]", prompt)
            cid = m.group(1) if m else "missing"
            return LLMComparisonResponse(
                standard_id=None,
                status="Covered",
                explanation="Instructional evidence directly covers this standard.",
                supported_aspects=["Core standard concept"],
                missing_aspects=[],
                cited_chunk_ids=[cid],
            )
        return ReportSynthesisSchema(prioritized_gaps=[], recommendations=[])

    mock_llm = MagicMock()
    mock_llm.invoke_structured.side_effect = fake_invoke_structured
    return mock_llm


# ============================================================================
# 1. DOCX Extraction, Table Preservation, Provenance & Guardrails
# ============================================================================

def test_docx_extraction_preserves_headings_tables_and_no_fake_pages(tmp_path):
    docx_bytes = _build_docx_bytes(
        paragraphs=[
            ("Unit 1: Rectangular Prism Volume", "Heading 1"),
            ("Students pack right rectangular prisms with unit cubes to measure volume.", None),
        ],
        tables=[
            [
                ["Lesson", "Focus Standard", "Activity"],
                ["Lesson 1", "5.GR.C.4", "Count unit cubes in cubic units"],
            ]
        ],
    )
    docx_path = tmp_path / "volume_unit.docx"
    docx_path.write_bytes(docx_bytes)

    val_res = validate_course_input(docx_path, is_pasted=False)
    assert val_res.is_valid is True
    assert val_res.status == "PASSED"

    extracted = extract_document_content(docx_path, course_id="DOCX-Math-5")
    assert extracted.filename == "volume_unit.docx"
    assert extracted.is_pasted is False
    assert len(extracted.pages) == 1
    assert extracted.pages[0].page_number is None
    assert "Unit 1: Rectangular Prism Volume" in extracted.pages[0].headings
    assert "Lesson 1 | 5.GR.C.4 | Count unit cubes in cubic units" in extracted.pages[0].text

    # Provenance guardrail accepts DOCX with page_number=None while still rejecting PDF with page_number=None
    ok_docx, err_docx = validate_evidence_provenance({
        "payload": {
            "course_id": "DOCX-Math-5",
            "document_id": extracted.document_id,
            "document_version": 1,
            "filename": "volume_unit.docx",
            "page_number": None,
            "chunk_id": "c1",
            "chunk_text": "Students pack right rectangular prisms with unit cubes to measure volume.",
        }
    })
    assert ok_docx is True and err_docx is None


def test_docx_validation_rejects_empty_corrupt_and_renamed_files(tmp_path):
    # 1. Zero-byte DOCX
    zero_docx = tmp_path / "zero.docx"
    zero_docx.write_bytes(b"")
    res_zero = validate_course_input(zero_docx)
    assert res_zero.is_valid is False

    # 2. Blank DOCX (valid OOXML with no text)
    blank_docx = tmp_path / "blank.docx"
    blank_docx.write_bytes(_build_docx_bytes(paragraphs=[("", None)]))
    res_blank = validate_course_input(blank_docx)
    assert res_blank.is_valid is False
    assert res_blank.status == "EMPTY_DOCUMENT_ERROR"

    # 3. Renamed plain text / corrupt DOCX
    fake_docx = tmp_path / "fake.docx"
    fake_docx.write_text("Not actually a Word archive", encoding="utf-8")
    res_fake = validate_course_input(fake_docx)
    assert res_fake.is_valid is False
    assert res_fake.status == "CORRUPT_DOCUMENT_ERROR"

    with pytest.raises(CorruptDocumentException):
        extract_document_content(fake_docx, course_id="Bad-DOCX")


def test_docx_standards_parsing_preserves_provenance_without_fake_page(tmp_path):
    std_docx = tmp_path / "mccrs_standards.docx"
    std_docx.write_bytes(
        _build_docx_bytes(
            paragraphs=[
                ("MARYLAND COLLEGE AND CAREER READY STANDARDS", "Heading 1"),
                ("5.GR.C.4", None),
                ("Recognize volume as an attribute of solid figures and understand concepts of volume measurement using unit cubes.", None),
                ("Previously 5.MD.C.3", None),
                ("5.GR.C.5", None),
                ("Relate volume to the operations of multiplication and addition.", None),
                ("a. Find the volume of a right rectangular prism with whole-number side lengths by packing it with unit cubes.", None),
                ("b. Apply the formulas V = l x w x h for rectangular prisms.", None),
            ]
        )
    )

    parsed = parse_standards_file(std_docx, save_to_active_cache=False)
    assert parsed.source_document == "mccrs_standards.docx"
    assert parsed.page_count is None
    assert parsed.total_parsed == 3
    ids = {s.standard_id for s in parsed.standards}
    assert ids == {"5.GR.C.4", "5.GR.C.5(a)", "5.GR.C.5(b)"}
    for rec in parsed.standards:
        assert rec.source_document == "mccrs_standards.docx"
        assert rec.source_page is None


# ============================================================================
# 2. End-to-End FastAPI Flows for DOCX & Pasted Text + Validation
# ============================================================================

def test_docx_end_to_end_upload_and_analysis(api_client_env):
    client, pipeline, _, _ = api_client_env

    course_docx = _build_docx_bytes(
        paragraphs=[
            ("Unit 1: Understanding Volume", "Heading 1"),
            ("Students measure volume of right rectangular prisms by packing unit cubes without gaps or overlaps (5.GR.C.4).", None),
        ],
        tables=[
            [
                ["Topic", "Description"],
                ["Cubic Units", "Measure volume in cubic centimeters, cubic inches, and cubic feet."],
            ]
        ],
    )
    standards_docx = _build_docx_bytes(
        paragraphs=[
            ("Common Core / State Math Standards", "Heading 1"),
            ("5.GR.C.4: Recognize volume as an attribute of solid figures and understand concepts of volume measurement using unit cubes.", None),
        ]
    )

    c_resp = client.post(
        "/api/v1/courses/upload",
        data={"course_id": "DOCX-Course-5"},
        files={
            "file": (
                "course_volume.docx",
                course_docx,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert c_resp.status_code == 200
    c_body = c_resp.json()
    assert c_body["status"] == "success"
    assert c_body["chunks_indexed"] >= 1
    assert c_body["total_pages"] is None

    # Confirm indexed chunk metadata in ChromaDB uses Bedrock Titan V2 and omits fake page_number
    stored = pipeline.indexer.collection.get(where={"course_id": "DOCX-Course-5"}, include=["metadatas"])
    assert len(stored["metadatas"]) >= 1
    meta = stored["metadatas"][0]
    assert meta["embedding_provider"] == "bedrock"
    assert meta["embedding_model"] == config.BEDROCK_EMBEDDING_MODEL_ID
    assert meta["embedding_dimensions"] == 1024
    assert "page_number" not in meta

    s_resp = client.post(
        "/api/v1/standards/upload",
        files={
            "file": (
                "standards_volume.docx",
                standards_docx,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert s_resp.status_code == 200
    s_body = s_resp.json()
    assert s_body["total_parsed"] >= 1
    assert s_body["page_count"] is None
    assert s_body["standards"][0]["source_page"] is None

    # Validation check: corrupt DOCX rejected with 422
    bad_docx_resp = client.post(
        "/api/v1/standards/upload",
        files={"file": ("corrupt.docx", b"not a valid zip docx", "application/octet-stream")},
    )
    assert bad_docx_resp.status_code == 422

    mock_llm = _mock_llm_for_analysis()
    with patch("agents.standards_comparator.get_shared_llm", return_value=mock_llm), \
         patch("agents.report_generator.get_shared_llm", return_value=mock_llm):
        a_resp = client.post("/api/v1/analyses", json={"course_id": "DOCX-Course-5"})

    assert a_resp.status_code == 200
    a_body = a_resp.json()
    assert a_body["execution_status"] == "COMPLETED"
    assert a_body["covered_count"] >= 1
    assert len(a_body["report"]["coverage_matrix"][0]["cited_chunk_ids"]) >= 1


def test_pasted_text_endpoints_and_end_to_end_analysis(api_client_env):
    client, _, _, _ = api_client_env

    # 1. Empty / whitespace validation returns 422
    r_empty_c = client.post("/api/v1/courses/text", json={"course_id": "Paste-Course", "text": "   \n\t  "})
    assert r_empty_c.status_code == 422

    r_empty_s = client.post("/api/v1/standards/text", json={"text": "   \n  "})
    assert r_empty_s.status_code == 422

    # 2. Index pasted course text & parse pasted standards text
    course_text = (
        "Lesson 1: Informational Reading Evidence. Students quote accurately from informational text "
        "when explaining explicit details and drawing inferences (RI.5.1)."
    )
    standards_text = (
        "Grade 5 Common Core ELA\n\n"
        "RI.5.1 Quote accurately from a text when explaining what the text says explicitly and when drawing inferences from the text."
    )

    c_resp = client.post(
        "/api/v1/courses/text",
        json={"course_id": "Paste-ELA-5", "text": course_text},
    )
    assert c_resp.status_code == 200
    assert c_resp.json()["status"] == "success"
    assert c_resp.json()["course_id"] == "Paste-ELA-5"
    assert c_resp.json()["chunks_indexed"] >= 1

    s_resp = client.post("/api/v1/standards/text", json={"text": standards_text})
    assert s_resp.status_code == 200
    assert s_resp.json()["total_parsed"] == 1
    assert s_resp.json()["standards"][0]["standard_id"] == "RI.5.1"

    mock_llm = _mock_llm_for_analysis()
    with patch("agents.standards_comparator.get_shared_llm", return_value=mock_llm), \
         patch("agents.report_generator.get_shared_llm", return_value=mock_llm):
        a_resp = client.post("/api/v1/analyses", json={"course_id": "Paste-ELA-5"})

    assert a_resp.status_code == 200
    body = a_resp.json()
    assert body["execution_status"] == "COMPLETED"
    assert body["total_standards"] == 1
    assert body["covered_count"] == 1
    assert client.get(body["exports"]["json_url"]).status_code == 200
    assert client.get(body["exports"]["csv_url"]).status_code == 200


def test_inline_pasted_analysis_and_frontend_three_mode_contract(api_client_env):
    client, _, _, _ = api_client_env

    # Verify inline pasted_course_text + pasted_standards_text on /api/v1/analyses still works
    mock_llm = _mock_llm_for_analysis()
    with patch("agents.standards_comparator.get_shared_llm", return_value=mock_llm), \
         patch("agents.report_generator.get_shared_llm", return_value=mock_llm):
        a_resp = client.post(
            "/api/v1/analyses",
            json={
                "course_id": "Inline-Paste-5",
                "pasted_course_text": "Lesson 1 teaches finding volume of rectangular prisms using unit cubes (5.GR.C.4).",
                "pasted_standards_text": "5.GR.C.4: Recognize volume as an attribute of solid figures and measure using unit cubes.",
            },
        )
    assert a_resp.status_code == 200
    assert a_resp.json()["execution_status"] == "COMPLETED"

    # Verify updated frontend HTML/CSS/JS assets expose all 3 input modes + table layout rules
    html = client.get("/").text
    for marker in (
        'data-target="course" data-mode="pdf"',
        'data-target="course" data-mode="docx"',
        'data-target="course" data-mode="text"',
        'data-target="standards" data-mode="pdf"',
        'data-target="standards" data-mode="docx"',
        'data-target="standards" data-mode="text"',
        'id="course-text-input"',
        'id="standards-text-input"',
        'class="col-explanation"',
    ):
        assert marker in html

    js = client.get("/js/app.js").text
    for marker in (
        "/api/v1/courses/text",
        "/api/v1/standards/text",
        "/api/v1/courses/upload",
        "/api/v1/standards/upload",
        "isCoursePreparedForCurrentInput",
        "isStandardsPreparedForCurrentInput",
    ):
        assert marker in js

    css = client.get("/css/style.css").text
    for marker in (".mode-selector", ".textarea-input", "table-layout: fixed", ".col-explanation"):
        assert marker in css
