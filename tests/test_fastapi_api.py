"""FastAPI backend endpoint and integration tests using FastAPI TestClient.

Tests:
  1. Health check endpoint
  2. Course PDF upload (Grade 5 ELA & Math from Inputs/), duplicate detection, and validation errors
  3. Target standards PDF upload (Grade 5 ELA & Math from Inputs/) and validation errors
  4. Starting curriculum gap analysis, retrieving results, and downloading JSON/CSV reports
  5. Separation of failed evaluations & MCP failures from genuine curriculum gaps
  6. CORS middleware configuration for local dev and AWS deployment origins
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

import config
from agent_state import CoverageStatus, EvaluationStatus, GapAnalysisReport
from agents.report_generator import ReportSynthesisSchema
from agents.standards_comparator import LLMComparisonResponse
from api.main import create_app
from rag.indexer import CourseIndexer
from rag.rag_pipeline import AtlasRAGPipeline
from reporting.exporter import CSV_COLUMNS


class _OfflineEmbeddingEngine:
    """Deterministic offline embedding engine for fast API integration tests."""

    provider_name = "bedrock"
    model_name = config.BEDROCK_EMBEDDING_MODEL_ID
    dimensions = config.DENSE_VECTOR_DIM
    tokenizer = None

    def _encode_one(self, text: str) -> tuple[np.ndarray, tuple[list[int], list[float]]]:
        lower = text.lower()
        vec = np.zeros(config.DENSE_VECTOR_DIM, dtype=np.float32)
        if any(k in lower for k in ("quote", "informational", "inference", "evidence", "text", "writing", "vocabulary")):
            vec[0] = 1.0
        if any(k in lower for k in ("volume", "prism", "cubic", "unit cube", "multiplication")):
            vec[1] = 1.0
        if np.linalg.norm(vec) == 0:
            vec[2] = 1.0
        vec = vec / np.linalg.norm(vec)

        token_ids = sorted({(abs(hash(w)) % 10000) + 1 for w in lower.split() if len(w) >= 3})
        if not token_ids:
            token_ids = [1]
        weights = [1.0 for _ in token_ids]
        return vec, (token_ids, weights)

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
def isolated_api_env(tmp_path, monkeypatch):
    """Provide an isolated FastAPI app + TestClient backed by tmp_path Qdrant and folders."""
    import rag.standards_parser as sp

    cache_path = tmp_path / "processed" / "active_standards.json"
    monkeypatch.setattr(sp, "ACTIVE_STANDARDS_CACHE_PATH", cache_path)

    uploads_dir = tmp_path / "uploads"
    reports_dir = tmp_path / "reports"
    qdrant_dir = str(tmp_path / "qdrant")

    indexer = CourseIndexer(qdrant_path=qdrant_dir, collection_name="api_test_chunks")
    pipeline = AtlasRAGPipeline(
        qdrant_path=qdrant_dir,
        embedding_engine=_OfflineEmbeddingEngine(),
        indexer=indexer,
    )

    app = create_app(
        pipeline=pipeline,
        uploads_dir=uploads_dir,
        reports_dir=reports_dir,
    )

    try:
        with TestClient(app) as client:
            yield client, app, pipeline, uploads_dir, reports_dir
    finally:
        pipeline.close()


def _make_scanned_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), 1)
    page.insert_image(pymupdf.Rect(50, 50, 200, 200), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


# ============================================================================
# 1. Health Endpoint
# ============================================================================

def test_health_endpoint_does_not_eagerly_load_pipeline(tmp_path):
    app = create_app(uploads_dir=tmp_path / "u", reports_dir=tmp_path / "r")
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["pipeline_loaded"] is False
        assert body["chroma_collection"] == config.get_chroma_collection_name()
        assert body["active_provider"] in ("gemini", "nvidia")


# ============================================================================
# 2. Course & Standards PDF Uploads + Validation
# ============================================================================

def test_upload_grade5_ela_and_math_pdfs_and_validation(isolated_api_env):
    client, _, _, _, _ = isolated_api_env

    ela_course_pdf = Path("Inputs/Grade_5_ELA_Sample_Curriculum.pdf")
    math_course_pdf = Path("Inputs/Grade 5 CKMathU1_FindingVolume_M.pdf")
    ela_std_pdf = Path("Inputs/Grade_5_Common_Core_ELA_Target_Standards.pdf")
    math_std_pdf = Path("Inputs/Grade 5 MCCRS_Target_Standards_M.pdf")

    # 1. Upload Grade 5 ELA course PDF
    with ela_course_pdf.open("rb") as f:
        r_ela = client.post(
            "/api/v1/courses/upload",
            data={"course_id": "Grade5-ELA"},
            files={"file": (ela_course_pdf.name, f, "application/pdf")},
        )
    assert r_ela.status_code == 200
    ela_data = r_ela.json()
    assert ela_data["status"] == "success"
    assert ela_data["course_id"] == "Grade5-ELA"
    assert ela_data["document_version"] == 1
    assert ela_data["chunks_indexed"] > 0

    # 2. Duplicate upload skips re-embedding
    with ela_course_pdf.open("rb") as f:
        r_dup = client.post(
            "/api/v1/courses/upload",
            data={"course_id": "Grade5-ELA"},
            files={"file": (ela_course_pdf.name, f, "application/pdf")},
        )
    assert r_dup.status_code == 200
    assert r_dup.json()["status"] == "skipped"
    assert r_dup.json()["reason"] == "duplicate_hash"

    # 3. Upload Grade 5 Math course PDF under separate course_id
    with math_course_pdf.open("rb") as f:
        r_math = client.post(
            "/api/v1/courses/upload",
            data={"course_id": "Grade5-Math-U1"},
            files={"file": (math_course_pdf.name, f, "application/pdf")},
        )
    assert r_math.status_code == 200
    assert r_math.json()["status"] == "success"
    assert r_math.json()["course_id"] == "Grade5-Math-U1"
    assert r_math.json()["chunks_indexed"] > 0

    # 4. Upload Grade 5 ELA standards PDF
    with ela_std_pdf.open("rb") as f:
        r_std_ela = client.post(
            "/api/v1/standards/upload",
            files={"file": (ela_std_pdf.name, f, "application/pdf")},
        )
    assert r_std_ela.status_code == 200
    std_ela = r_std_ela.json()
    assert std_ela["total_parsed"] == 12
    assert {s["standard_id"] for s in std_ela["standards"]} == {
        "RI.5.1", "RI.5.2", "RI.5.5", "RI.5.7", "RI.5.8", "RI.5.9",
        "RL.5.4", "W.5.1", "W.5.7", "SL.5.1", "SL.5.5", "L.5.4",
    }

    # 5. Upload Grade 5 Math standards PDF
    with math_std_pdf.open("rb") as f:
        r_std_math = client.post(
            "/api/v1/standards/upload",
            files={"file": (math_std_pdf.name, f, "application/pdf")},
        )
    assert r_std_math.status_code == 200
    math_ids = [s["standard_id"] for s in r_std_math.json()["standards"]]
    assert "5.GR.C.4" in math_ids
    assert "5.GR.C.5(a)" in math_ids
    assert "5.GR.C.5" not in math_ids

    # 6. Validation errors
    r_empty = client.post(
        "/api/v1/courses/upload",
        data={"course_id": "Bad-Course"},
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert r_empty.status_code == 422

    r_bad_ext = client.post(
        "/api/v1/courses/upload",
        data={"course_id": "Bad-Course"},
        files={"file": ("archive.zip", b"PK00", "application/zip")},
    )
    assert r_bad_ext.status_code == 422

    r_scanned = client.post(
        "/api/v1/courses/upload",
        data={"course_id": "Scanned-Course"},
        files={"file": ("scanned.pdf", _make_scanned_pdf_bytes(), "application/pdf")},
    )
    assert r_scanned.status_code == 422
    assert "OCR is required" in r_scanned.json()["detail"]

    r_bad_course_id = client.post(
        "/api/v1/courses/upload",
        data={"course_id": "   "},
        files={"file": ("doc.txt", b"Valid text content", "text/plain")},
    )
    assert r_bad_course_id.status_code == 400

    r_empty_std = client.post(
        "/api/v1/standards/upload",
        files={"file": ("empty_std.pdf", b"", "application/pdf")},
    )
    assert r_empty_std.status_code == 422


# ============================================================================
# 3. End-to-End Analysis Execution, Results Retrieval, and Report Downloads
# ============================================================================

def test_analysis_execution_retrieval_and_exports_with_ela_pdfs(isolated_api_env):
    client, _, _, _, reports_dir = isolated_api_env

    ela_course_pdf = Path("Inputs/Grade_5_ELA_Sample_Curriculum.pdf")
    ela_std_pdf = Path("Inputs/Grade_5_Common_Core_ELA_Target_Standards.pdf")

    with ela_course_pdf.open("rb") as f:
        assert client.post(
            "/api/v1/courses/upload",
            data={"course_id": "Grade5-ELA"},
            files={"file": (ela_course_pdf.name, f, "application/pdf")},
        ).status_code == 200

    with ela_std_pdf.open("rb") as f:
        std_resp = client.post(
            "/api/v1/standards/upload",
            files={"file": (ela_std_pdf.name, f, "application/pdf")},
        )
    assert std_resp.status_code == 200

    # Mock LLM deterministically to avoid live API calls while using real retrieval & provenance
    def fake_invoke_structured(messages, schema):
        if schema.__name__ == "LLMComparisonResponse":
            user_prompt = messages[1].content
            # Extract first retrieved chunk id from prompt '[<chunk_id>]'
            import re
            m = re.search(r"RETRIEVED COURSE EVIDENCE:\s*\[([^\]]+)\]", user_prompt)
            cid = m.group(1) if m else "missing"
            if "RI.5.1" in user_prompt:
                return LLMComparisonResponse(
                    standard_id="RI.5.1",
                    status="Covered",
                    explanation="Covered in informational reading lessons.",
                    supported_aspects=["Quoting accurately"],
                    missing_aspects=[],
                    cited_chunk_ids=[cid],
                )
            return LLMComparisonResponse(
                standard_id=None,
                status="Gap",
                explanation="Tangential mention only.",
                supported_aspects=[],
                missing_aspects=["Dedicated instructional practice"],
                cited_chunk_ids=[cid],
            )
        return ReportSynthesisSchema(prioritized_gaps=[], recommendations=[])

    mock_llm = MagicMock()
    mock_llm.invoke_structured.side_effect = fake_invoke_structured

    with patch("agents.standards_comparator.get_shared_llm", return_value=mock_llm), \
         patch("agents.report_generator.get_shared_llm", return_value=mock_llm):
        run_resp = client.post(
            "/api/v1/analyses",
            json={"course_id": "Grade5-ELA"},
        )

    assert run_resp.status_code == 200
    body = run_resp.json()
    analysis_id = body["analysis_id"]
    assert body["course_id"] == "Grade5-ELA"
    assert body["execution_status"] == "COMPLETED"
    assert body["is_incomplete"] is False
    assert body["failed_count"] == 0
    assert body["total_standards"] == 12
    assert body["evaluated_count"] == 12
    assert body["report"] is not None
    assert body["exports"]["json_filename"].endswith(".json")
    assert body["exports"]["csv_filename"].endswith(".csv")

    # Retrieve by ID and via list endpoint
    get_resp = client.get(f"/api/v1/analyses/{analysis_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["analysis_id"] == analysis_id

    list_resp = client.get("/api/v1/analyses")
    assert list_resp.status_code == 200
    assert any(a["analysis_id"] == analysis_id for a in list_resp.json()["analyses"])

    # Download JSON report
    json_dl = client.get(body["exports"]["json_url"])
    assert json_dl.status_code == 200
    parsed_report = GapAnalysisReport.model_validate_json(json_dl.text)
    assert parsed_report.course_id == "Grade5-ELA"
    assert parsed_report.total_standards == 12

    # Download CSV report
    csv_dl = client.get(body["exports"]["csv_url"])
    assert csv_dl.status_code == 200
    rows = list(csv.reader(io.StringIO(csv_dl.content.decode("utf-8-sig"))))
    assert rows[0] == CSV_COLUMNS
    assert len(rows) == 13  # 1 header + 12 standards

    # Error handling on missing course, bad report format, and path traversal
    assert client.post("/api/v1/analyses", json={"course_id": "Unknown-Course"}).status_code == 404
    assert client.get(f"/api/v1/analyses/{analysis_id}/reports/xml").status_code == 400
    assert client.get("/api/v1/analyses/nonexistent_id").status_code == 404


# ============================================================================
# 4. Failed Executions Remain Separate from Genuine Curriculum Gaps
# ============================================================================

def test_partial_evaluation_failure_stays_separate_from_gaps(isolated_api_env):
    client, _, _, _, _ = isolated_api_env

    math_course_pdf = Path("Inputs/Grade 5 CKMathU1_FindingVolume_M.pdf")
    math_std_pdf = Path("Inputs/Grade 5 MCCRS_Target_Standards_M.pdf")

    with math_course_pdf.open("rb") as f:
        assert client.post(
            "/api/v1/courses/upload",
            data={"course_id": "Grade5-Math-U1"},
            files={"file": (math_course_pdf.name, f, "application/pdf")},
        ).status_code == 200

    with math_std_pdf.open("rb") as f:
        assert client.post(
            "/api/v1/standards/upload",
            files={"file": (math_std_pdf.name, f, "application/pdf")},
        ).status_code == 200

    def flaky_structured(messages, schema):
        if schema.__name__ == "LLMComparisonResponse":
            user_prompt = messages[1].content
            import re
            m = re.search(r"RETRIEVED COURSE EVIDENCE:\s*\[([^\]]+)\]", user_prompt)
            cid = m.group(1) if m else "missing"
            if "5.GR.C.4" in user_prompt:
                # Simulate H1 bad status -> must become FAILED, never Gap or Covered
                return SimpleNamespace(
                    status="Not Covered",
                    explanation="Malformed status",
                    supported_aspects=[],
                    missing_aspects=[],
                    cited_chunk_ids=[cid],
                )
            return LLMComparisonResponse(
                standard_id=None,
                status="Covered",
                explanation="Taught in CKMath Unit 1.",
                supported_aspects=["Volume lessons"],
                missing_aspects=[],
                cited_chunk_ids=[cid],
            )
        return ReportSynthesisSchema(prioritized_gaps=[], recommendations=[])

    mock_llm = MagicMock()
    mock_llm.invoke_structured.side_effect = flaky_structured

    with patch("agents.standards_comparator.get_shared_llm", return_value=mock_llm), \
         patch("agents.report_generator.get_shared_llm", return_value=mock_llm):
        resp = client.post("/api/v1/analyses", json={"course_id": "Grade5-Math-U1"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["execution_status"] == "COMPLETED_WITH_FAILURES"
    assert body["is_incomplete"] is True
    assert body["failed_count"] == 1
    assert body["gap_count"] == 0
    assert body["no_evidence_count"] == 0
    assert body["evaluated_count"] == body["total_standards"] - 1
    failed_items = [
        c for c in body["report"]["coverage_matrix"]
        if c["evaluation_status"] == EvaluationStatus.FAILED.value
    ]
    assert len(failed_items) == 1
    assert failed_items[0]["standard_id"] == "5.GR.C.4"
    assert failed_items[0]["status"] is None


def test_workflow_mcp_failure_returns_502_and_failed_status(isolated_api_env, monkeypatch):
    client, _, _, _, _ = isolated_api_env

    async def broken_map(*args, **kwargs):
        raise RuntimeError("Course retrieval technical error (status='RAW_TEXT')")

    monkeypatch.setattr("agents.content_mapper.map_course_content", broken_map)

    resp = client.post(
        "/api/v1/analyses",
        json={
            "course_id": "Grade5-ELA-Fail",
            "pasted_course_text": "Lesson 1 teaches reading informational texts and citing quotes.",
            "pasted_standards_text": "RI.5.1 Quote accurately from a text when explaining what the text says explicitly.",
        },
    )
    assert resp.status_code == 502
    detail = resp.json()
    assert detail["execution_status"] == "FAILED"
    failed_id = detail["analysis_id"]

    status_resp = client.get(f"/api/v1/analyses/{failed_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["execution_status"] == "FAILED"
    assert status_resp.json()["is_incomplete"] is True
    assert status_resp.json()["gap_count"] == 0
    assert status_resp.json()["no_evidence_count"] == 0


# ============================================================================
# 6. CORS Configuration Verification (Local Dev & AWS Environment Origins)
# ============================================================================

def test_cors_local_default_origins_and_disallowed_origin_rejection(isolated_api_env):
    client, _, _, _, _ = isolated_api_env

    # Allowed local origin on simple GET request
    ok_resp = client.get("/health", headers={"Origin": "http://localhost:8000"})
    assert ok_resp.status_code == 200
    assert ok_resp.headers.get("access-control-allow-origin") == "http://localhost:8000"
    assert ok_resp.headers.get("access-control-allow-credentials") is None

    # Allowed preflight OPTIONS for JSON POST
    preflight_ok = client.options(
        "/api/v1/analyses",
        headers={
            "Origin": "http://127.0.0.1:8000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert preflight_ok.status_code == 200
    assert preflight_ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"
    allowed_methods = preflight_ok.headers.get("access-control-allow-methods", "")
    assert "POST" in allowed_methods
    assert "GET" in allowed_methods
    assert "DELETE" not in allowed_methods
    assert "PUT" not in allowed_methods

    # Disallowed method rejected on preflight
    preflight_bad_method = client.options(
        "/api/v1/analyses",
        headers={
            "Origin": "http://127.0.0.1:8000",
            "Access-Control-Request-Method": "DELETE",
        },
    )
    assert preflight_bad_method.status_code == 400

    # Disallowed origin rejected on preflight and omitted from simple GET
    preflight_bad_origin = client.options(
        "/api/v1/analyses",
        headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight_bad_origin.status_code == 400
    assert "access-control-allow-origin" not in preflight_bad_origin.headers

    simple_bad_origin = client.get("/health", headers={"Origin": "https://untrusted.example.com"})
    assert simple_bad_origin.status_code == 200
    assert "access-control-allow-origin" not in simple_bad_origin.headers


def test_cors_aws_env_configuration_and_wildcard_rejection(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS",
        "https://d12345.cloudfront.net/, https://atlas.example.com",
    )
    assert config.get_cors_allowed_origins() == [
        "https://d12345.cloudfront.net",
        "https://atlas.example.com",
    ]

    app = create_app(
        uploads_dir=tmp_path / "uploads",
        reports_dir=tmp_path / "reports",
    )
    with TestClient(app) as client:
        allowed = client.get("/health", headers={"Origin": "https://d12345.cloudfront.net"})
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "https://d12345.cloudfront.net"

        blocked = client.get("/health", headers={"Origin": "http://localhost:8000"})
        assert blocked.status_code == 200
        assert "access-control-allow-origin" not in blocked.headers

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "*")
    with pytest.raises(ValueError, match="Wildcard"):
        config.get_cors_allowed_origins()
