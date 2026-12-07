"""Frontend serving, contract alignment, and end-to-end UI API integration tests.

Verifies:
  1. FastAPI serves a standalone single-file frontend/index.html at GET / with inline <style> and <script>.
  2. No frontend framework dependencies, external CSS/JS files, or exposed API secrets/credentials in static assets.
  3. Frontend JS references exact FastAPI endpoints and respects H1-H6/H4 guarantees.
  4. Full frontend workflow via FastAPI TestClient using Inputs/ Grade 5 ELA PDFs:
     - Health check
     - Course & Target Standards PDF upload + validation errors
     - Analysis execution (success + partial FAILED separation + MCP 502 error handling)
     - All 4 report sections present in payload (coverage_matrix, prioritized_gaps,
       recommendations, cited_chunk_ids)
     - JSON and CSV report downloads
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

import config
from agent_state import (
    CoverageStatus,
    CurriculumRecommendation,
    EvaluationStatus,
    PrioritizedGap,
)
from agents.report_generator import ReportSynthesisSchema
from agents.standards_comparator import LLMComparisonResponse
from api.main import create_app
from rag.indexer import CourseIndexer
from rag.rag_pipeline import AtlasRAGPipeline
from reporting.exporter import CSV_COLUMNS


class _OfflineEmbeddingEngine:
    """Deterministic offline embedding engine for frontend/FastAPI integration tests."""

    provider_name = "bedrock"
    model_name = config.BEDROCK_EMBEDDING_MODEL_ID
    dimensions = config.DENSE_VECTOR_DIM
    tokenizer = None

    def _encode_one(self, text: str) -> tuple[np.ndarray, tuple[list[int], list[float]]]:
        lower = text.lower()
        vec = np.zeros(config.DENSE_VECTOR_DIM, dtype=np.float32)
        if any(k in lower for k in ("quote", "informational", "inference", "evidence", "text", "writing")):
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
def frontend_client(tmp_path, monkeypatch):
    """Isolated FastAPI client configured with ChromaDB and serving frontend/."""
    import rag.standards_parser as sp

    cache_path = tmp_path / "processed" / "active_standards.json"
    monkeypatch.setattr(sp, "ACTIVE_STANDARDS_CACHE_PATH", cache_path)

    uploads_dir = tmp_path / "uploads"
    reports_dir = tmp_path / "reports"
    chroma_dir = str(tmp_path / "chroma")

    indexer = CourseIndexer(chroma_path=chroma_dir, collection_name="frontend_test_chunks")
    pipeline = AtlasRAGPipeline(
        chroma_path=chroma_dir,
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
            yield client, pipeline, uploads_dir, reports_dir
    finally:
        pipeline.close()


# ============================================================================
# 1. Static Frontend Serving & Security/Constraint Checks
# ============================================================================

def test_frontend_static_assets_served_by_fastapi(frontend_client):
    client, _, _, _ = frontend_client

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "text/html" in r_html.headers["content-type"]
    html = r_html.text

    assert "Curriculum Gap Analysis" in html
    assert "<style>" in html and "</style>" in html
    assert "<script>" in html and "</script>" in html
    assert 'href="css/style.css"' not in html
    assert 'src="js/app.js"' not in html
    assert "<link rel=\"stylesheet\"" not in html.lower()
    assert not re.search(r"<script\b[^>]*\bsrc=", html, re.IGNORECASE)

    # Confirm frontend/ contains only standalone index.html and removed CSS/JS routes return 404
    frontend_files = [p.name for p in Path("frontend").rglob("*") if p.is_file()]
    assert frontend_files == ["index.html"]
    assert client.get("/css/style.css").status_code == 404
    assert client.get("/js/app.js").status_code == 404

    # Ensure all 4 workflow steps and 4 result tabs exist in HTML
    assert "Upload Documents" in html
    assert "Run Analysis" in html
    assert "Analysis Results" in html
    assert "Export Reports" in html
    assert "Coverage Matrix" in html
    assert "Prioritized Gaps" in html
    assert "Recommendations" in html
    assert "Evidence &amp; Provenance" in html

    # Ensure failed-evaluation panel and loading panel (no fabricated progress bar %)
    assert 'id="execution-failure-panel"' in html
    assert 'id="loading-panel"' in html
    assert "Intro-CS-101" not in html

    # No frontend frameworks / external CDN bundles
    lower_html = html.lower()
    for forbidden in ("react", "angular", "vue", "svelte", "unpkg.com", "jsdelivr.net", "cdnjs."):
        assert forbidden not in lower_html

    # Embedded CSS tokens & table layout preserved
    for css_marker in ("--navy-", "--turquoise-", "--green-", ".provenance-table", "table-layout: fixed"):
        assert css_marker in html

    # Exact FastAPI endpoints & ExportLinks payload properties wired in embedded JS
    for endpoint in (
        "/health",
        "/api/v1/courses/upload",
        "/api/v1/standards/upload",
        "/api/v1/analyses",
        "exports.json_url",
        "exports.csv_url",
    ):
        assert endpoint in html

    # Ensure no credentials/secrets or browser token storage appear in standalone HTML/JS
    for secret_marker in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "GEMINI_API_KEY",
        "NVIDIA_API_KEY",
        "AKIA",
        "AIza",
        "nvapi-",
        "localStorage",
        "sessionStorage",
        "Intro-CS-101",
    ):
        assert secret_marker not in html


# ============================================================================
# 2. Frontend-Contract End-to-End Flow via FastAPI
# ============================================================================

def test_frontend_api_flow_with_partial_failure_and_exports(frontend_client):
    client, _, _, _ = frontend_client

    # Step 0: Health check populates header badge & ChromaDB/provider pill
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert "active_provider" in health
    assert "active_model" in health
    assert "chroma_collection" in health

    # Step 1: Invalid upload error handling (empty PDF & whitespace Course ID)
    bad_course = client.post(
        "/api/v1/courses/upload",
        data={"course_id": "   "},
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert bad_course.status_code in (400, 422)
    assert "detail" in bad_course.json()

    bad_std = client.post(
        "/api/v1/standards/upload",
        files={"file": ("archive.zip", b"PK00", "application/zip")},
    )
    assert bad_std.status_code == 422
    assert "detail" in bad_std.json()

    # Step 1 (Valid): Upload Grade 5 ELA Course & Target Standards PDFs
    ela_course = Path("Inputs/Grade_5_ELA_Sample_Curriculum.pdf")
    ela_stds = Path("Inputs/Grade_5_Common_Core_ELA_Target_Standards.pdf")

    with ela_course.open("rb") as f:
        c_resp = client.post(
            "/api/v1/courses/upload",
            data={"course_id": "ELA-UI-Check"},
            files={"file": (ela_course.name, f, "application/pdf")},
        )
    assert c_resp.status_code == 200
    c_data = c_resp.json()
    assert c_data["course_id"] == "ELA-UI-Check"
    assert c_data["chunks_indexed"] > 0

    with ela_stds.open("rb") as f:
        s_resp = client.post(
            "/api/v1/standards/upload",
            files={"file": (ela_stds.name, f, "application/pdf")},
        )
    assert s_resp.status_code == 200
    s_data = s_resp.json()
    assert s_data["total_parsed"] > 0

    # Step 2: Run analysis with deterministic mocked LLM where:
    #  - Evaluated standard #1 is Covered with real cited chunk ID
    #  - Evaluated standard #2 returns malformed H1 status ("Not Covered") -> FAILED, never Gap!
    #  - Remaining evaluated standards are Genuine Gaps
    eval_calls = {"count": 0}

    def fake_invoke_structured(messages, schema):
        if schema.__name__ == "LLMComparisonResponse":
            eval_calls["count"] += 1
            prompt_text = messages[1].content
            m = re.search(r"RETRIEVED COURSE EVIDENCE:\s*\[([^\]]+)\]", prompt_text)
            cid = m.group(1) if m else "missing"
            if eval_calls["count"] == 1:
                return LLMComparisonResponse(
                    standard_id="RI.5.1",
                    status="Covered",
                    explanation="Direct textual evidence supports quoting accurately.",
                    supported_aspects=["Quoting accurately"],
                    missing_aspects=[],
                    cited_chunk_ids=[cid],
                )
            if eval_calls["count"] == 2:
                return SimpleNamespace(
                    status="Not Covered",
                    explanation="Malformed H1 status must fail evaluation instead of becoming Covered/Gap.",
                    supported_aspects=[],
                    missing_aspects=[],
                    cited_chunk_ids=[cid],
                )
            return LLMComparisonResponse(
                standard_id=None,
                status="Gap",
                explanation="Standard not adequately covered in lessons.",
                supported_aspects=[],
                missing_aspects=["Core alignment"],
                cited_chunk_ids=[cid],
            )
        return ReportSynthesisSchema(
            prioritized_gaps=[
                PrioritizedGap(
                    standard_id="RI.5.3",
                    priority="High",
                    missing_aspects=["Explaining text relationships"],
                    pedagogical_rationale="Core informational relationship analysis is missing.",
                )
            ],
            recommendations=[
                CurriculumRecommendation(
                    recommendation_id="REC-01",
                    title="Add Text Relationship Inquiry",
                    target_standards=["RI.5.3"],
                    action_plan="Introduce structured reading logs tracing event relationships.",
                    suggested_topics=["Causal and chronological event tracing"],
                    estimated_effort="Medium",
                )
            ],
        )

    mock_llm = MagicMock()
    mock_llm.invoke_structured.side_effect = fake_invoke_structured

    with patch("agents.standards_comparator.get_shared_llm", return_value=mock_llm), \
         patch("agents.report_generator.get_shared_llm", return_value=mock_llm):
        run_resp = client.post(
            "/api/v1/analyses",
            json={"course_id": "ELA-UI-Check"},
        )

    assert run_resp.status_code == 200
    payload = run_resp.json()
    analysis_id = payload["analysis_id"]
    report = payload["report"]

    # Verify all 4 result sections + separation of FAILED from Gap
    assert eval_calls["count"] >= 2
    assert report["failed_count"] == 1
    assert report["is_incomplete"] is True
    failed_entries = [
        row for row in report["coverage_matrix"]
        if row["evaluation_status"] == EvaluationStatus.FAILED.value
    ]
    assert len(failed_entries) == 1
    assert failed_entries[0]["status"] is None  # Never turned into Gap or Covered
    failed_sid = failed_entries[0]["standard_id"]

    assert len(report["prioritized_gaps"]) >= 1
    assert all(g["standard_id"] != failed_sid for g in report["prioritized_gaps"])
    assert {"standard_id", "priority", "missing_aspects", "pedagogical_rationale"}.issubset(
        report["prioritized_gaps"][0].keys()
    )

    assert len(report["recommendations"]) >= 1
    assert {"recommendation_id", "title", "target_standards", "action_plan", "estimated_effort"}.issubset(
        report["recommendations"][0].keys()
    )

    covered_entries = [
        row for row in report["coverage_matrix"]
        if row["status"] == CoverageStatus.COVERED.value
    ]
    assert len(covered_entries) >= 1
    assert len(covered_entries[0]["cited_chunk_ids"]) >= 1

    # Saved analyses list endpoint used by header dropdown
    list_resp = client.get("/api/v1/analyses")
    assert list_resp.status_code == 200
    assert any(item["analysis_id"] == analysis_id for item in list_resp.json()["analyses"])

    get_resp = client.get(f"/api/v1/analyses/{analysis_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["analysis_id"] == analysis_id

    # Step 4: Report downloads (JSON & CSV)
    json_dl = client.get(payload["exports"]["json_url"])
    assert json_dl.status_code == 200
    assert "attachment" in json_dl.headers.get("content-disposition", "")
    parsed_json = json.loads(json_dl.content.decode("utf-8"))
    assert parsed_json["course_id"] == "ELA-UI-Check"
    assert len(parsed_json["coverage_matrix"]) == len(report["coverage_matrix"])

    csv_dl = client.get(payload["exports"]["csv_url"])
    assert csv_dl.status_code == 200
    assert "attachment" in csv_dl.headers.get("content-disposition", "")
    rows = list(csv.reader(io.StringIO(csv_dl.content.decode("utf-8-sig"))))
    assert rows[0] == CSV_COLUMNS
    assert len(rows) == 1 + len(report["coverage_matrix"])


def test_frontend_handles_mcp_technical_failure_separately(frontend_client, monkeypatch):
    client, _, _, _ = frontend_client

    ela_course = Path("Inputs/Grade_5_ELA_Sample_Curriculum.pdf")
    ela_stds = Path("Inputs/Grade_5_Common_Core_ELA_Target_Standards.pdf")

    with ela_course.open("rb") as f:
        assert client.post(
            "/api/v1/courses/upload",
            data={"course_id": "ELA-MCP-Err"},
            files={"file": (ela_course.name, f, "application/pdf")},
        ).status_code == 200
    with ela_stds.open("rb") as f:
        assert client.post(
            "/api/v1/standards/upload",
            files={"file": (ela_stds.name, f, "application/pdf")},
        ).status_code == 200

    async def broken_map(*args, **kwargs):
        raise RuntimeError("MCP retrieval returned RAW_TEXT")

    monkeypatch.setattr("agents.content_mapper.map_course_content", broken_map)

    err_resp = client.post(
        "/api/v1/analyses",
        json={"course_id": "ELA-MCP-Err"},
    )

    assert err_resp.status_code == 502
    body = err_resp.json()
    assert body["execution_status"] == "FAILED"
    assert "RAW_TEXT" in body["detail"]


def test_standards_upload_rejects_non_pdf_with_422(frontend_client):
    """Regression: .txt, .md, other non-PDF extensions, and corrupt PDFs must return HTTP 422, never 500."""
    client, _, _, _ = frontend_client

    for filename, content, mime in (
        ("standards.txt", b"RI.5.1 Quote accurately from a text.", "text/plain"),
        ("standards.md", b"# Standards\n- RI.5.1 Quote accurately.", "text/markdown"),
        ("standards.zip", b"PK\x03\x04", "application/zip"),
        ("corrupt.pdf", b"not actually pdf bytes", "application/pdf"),
    ):
        resp = client.post(
            "/api/v1/standards/upload",
            files={"file": (filename, content, mime)},
        )
        assert resp.status_code == 422, f"Expected 422 for {filename}, got {resp.status_code}: {resp.text}"
        detail = resp.json().get("detail", "")
        assert detail

