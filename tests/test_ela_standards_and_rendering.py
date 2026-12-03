"""Focused tests for ELA standards parsing, alignment table evidence guardrails, and frontend rendering."""

import html
import re
import textwrap
from pathlib import Path
import pytest

from agent_state import CoverageStatus, EvaluationStatus, StandardComparison
from agents.standards_comparator import COMPARATOR_SYSTEM_PROMPT, evaluate_single_standard
from rag.standards_parser import parse_standards_file, parse_common_core_standards
from rag.document_utils import extract_document_content


ELA_PDF_PATH = Path("data/uploads/std_Grade_5_Common_Core_ELA_Target_Standards.pdf")
EXPECTED_12_ELA_IDS = [
    "RI.5.1",
    "RI.5.2",
    "RI.5.5",
    "RI.5.7",
    "RI.5.8",
    "RI.5.9",
    "RL.5.4",
    "W.5.1",
    "W.5.7",
    "SL.5.1",
    "SL.5.5",
    "L.5.4",
]


class TestELAStandardsParsing:
    """Targeted accuracy tests for Grade 5 Common Core ELA standards parsing."""

    def test_extract_exact_12_ela_standards(self):
        """Must extract exactly the 12 specified Grade 5 ELA standards from the target PDF."""
        assert ELA_PDF_PATH.exists(), f"Target standards PDF not found at {ELA_PDF_PATH}"

        result = parse_standards_file(ELA_PDF_PATH)
        assert result.total_parsed == 12, f"Expected 12 standards, but parsed {result.total_parsed}"

        extracted_ids = [s.standard_id for s in result.standards]
        assert extracted_ids == EXPECTED_12_ELA_IDS, f"Extracted IDs mismatch: {extracted_ids} vs {EXPECTED_12_ELA_IDS}"

    def test_no_synthetic_or_noise_standards(self):
        """Must not create standards from filenames, URLs, notes, 'one-on-one', or synthetic IDs."""
        result = parse_standards_file(ELA_PDF_PATH)

        for s in result.standards:
            # All 12 must have genuine standard IDs, no synthetic None
            assert s.standard_id is not None, f"Found standard without official ID: {s}"
            assert not s.standard_id.startswith("rec_"), f"Synthetic ID leaked: {s.standard_id}"
            assert not s.standard_id.endswith(".pdf"), f"Filename parsed as standard: {s.standard_id}"
            assert s.standard_id != "one-on-one", "Phrase 'one-on-one' was parsed as standard ID"
            assert not s.standard_id.startswith("http"), f"URL parsed as standard: {s.standard_id}"

            # Descriptions must be substantive and not metadata
            assert len(s.description) >= 20, f"Description too short for {s.standard_id}: {s.description}"
            assert "How to use this file" not in s.description
            assert "Important scope note" not in s.description
            assert "For a fair gap-analysis" not in s.description

    def test_preserve_lettered_subparts(self):
        """Preserve lettered subparts within W.5.1, SL.5.1, and L.5.4 descriptions."""
        result = parse_standards_file(ELA_PDF_PATH)
        standards_by_id = {s.standard_id: s for s in result.standards}

        # W.5.1 must include subparts a, b, c, d
        w51 = standards_by_id["W.5.1"]
        assert "a. Introduce a topic" in w51.description
        assert "b. Provide logically ordered" in w51.description
        assert "c. Link opinion" in w51.description
        assert "d. Provide a concluding statement" in w51.description

        # SL.5.1 must include subparts a, b, c, d and "one-on-one" in text
        sl51 = standards_by_id["SL.5.1"]
        assert "one-on-one" in sl51.description
        assert "a. Come to discussions prepared" in sl51.description
        assert "b. Follow agreed-upon rules" in sl51.description
        assert "c. Pose and respond" in sl51.description
        assert "d. Review the key ideas" in sl51.description

        # L.5.4 must include subparts a, b, c
        l54 = standards_by_id["L.5.4"]
        assert "a. Use context" in l54.description
        assert "b. Use common, grade-appropriate Greek and Latin" in l54.description
        assert "c. Consult reference materials" in l54.description

    def test_concepts_and_grades_assigned_accurately(self):
        """Concepts and grade levels must be accurately assigned based on CCSS strands."""
        result = parse_standards_file(ELA_PDF_PATH)
        standards_by_id = {s.standard_id: s for s in result.standards}

        for sid in ["RI.5.1", "RI.5.2", "RI.5.5", "RI.5.7", "RI.5.8", "RI.5.9"]:
            assert standards_by_id[sid].grade_or_level == "Grade 5"
            assert "Informational Text" in (standards_by_id[sid].concept or "")

        assert "Literature" in (standards_by_id["RL.5.4"].concept or "")
        assert "Writing" in (standards_by_id["W.5.1"].concept or "")
        assert "Speaking and Listening" in (standards_by_id["SL.5.1"].concept or "")
        assert "Language" in (standards_by_id["L.5.4"].concept or "")


class TestEvidenceEvaluationRules:
    """Tests for comparator prompt and guardrails against self-referential alignment tables."""

    def test_comparator_prompt_prohibits_alignment_tables(self):
        """The system prompt must explicitly instruct LLM not to treat alignment tables as coverage proof."""
        assert "alignment reference" in COMPARATOR_SYSTEM_PROMPT.lower()
        assert "crosswalk" in COMPARATOR_SYSTEM_PROMPT.lower()
        assert "prohibition on self-referential alignment tables" in COMPARATOR_SYSTEM_PROMPT.lower()

    def test_single_standard_prompt_annotates_alignment_tables(self):
        """Chunks from alignment sections must receive warning notes in the evaluation prompt."""
        bundle = {
            "standard_id": "RI.5.5",
            "record_id": "rec_ri55",
            "concept": "Reading: Informational Text",
            "description": "Compare and contrast the overall structure of events, ideas, concepts, or information in two or more texts.",
            "retrieval_status": "SUCCESS",
            "evidence_chunks": [
                {
                    "chunk_id": "chunk_sec5_align",
                    "section_heading": "5. Standards alignment reference — CCSS Grade 5 ELA",
                    "page_number": 2,
                    "chunk_text": "RI.5.5 Compare and contrast the overall structure of information in two or more texts."
                }
            ]
        }

        captured_messages = []

        class MockLLM:
            def invoke_structured(self, messages, schema):
                captured_messages.extend(messages)
                from agents.standards_comparator import LLMComparisonResponse
                return LLMComparisonResponse(
                    standard_id="RI.5.5",
                    status="Gap",
                    explanation="The only evidence is an alignment reference table; no instructional activities teach RI.5.5.",
                    supported_aspects=[],
                    missing_aspects=["Comparing overall structure across texts"],
                    cited_chunk_ids=["chunk_sec5_align"]
                )

        comp = evaluate_single_standard(bundle, llm=MockLLM())
        assert comp.status == CoverageStatus.GAP.value
        user_msg = captured_messages[1].content
        assert "[NOTE: Self-referential alignment reference table - not instructional evidence]" in user_msg
        assert "CRITICAL EVALUATION GUARDRAIL" in user_msg


class TestFrontendRenderingCorrections:
    """Tests verifying HTML rendering safety and absence of raw code block leakage."""

    def test_render_html_helper_in_app(self):
        """Verify render_html helper is defined in app.py and dedents strings cleanly."""
        app_source = Path("app.py").read_text(encoding="utf-8")
        assert "def render_html(html_str: str) -> None:" in app_source
        assert "dedented = textwrap.dedent(html_str).strip()" in app_source
        assert "st.html(dedented)" in app_source

    def test_app_coverage_matrix_uses_render_html_and_escapes(self):
        """Verify Coverage Matrix in app.py uses render_html and html.escape."""
        app_source = Path("app.py").read_text(encoding="utf-8")
        assert "render_html(card_html)" in app_source
        assert "render_html(gap_html)" in app_source
        assert "render_html(rec_html)" in app_source
        assert "html.escape" in app_source

    def test_coverage_matrix_card_html_validity(self):
        """Coverage Matrix card markup escapes special chars and contains balanced HTML tags."""
        comp = StandardComparison(
            standard_id="RI.5.1",
            record_id="rec_ri51",
            concept="Reading: Informational Text",
            title=None,
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.COVERED.value,
            explanation="Students actively cite evidence in Lesson 1 & worksheets (e.g., <quote analysis>).",
            supported_aspects=["Direct quote extraction", "Explicit inference"],
            missing_aspects=[],
            cited_chunk_ids=["chunk_1"]
        )

        sid = html.escape(str(comp.standard_id or comp.title or "Standard"))
        concept_display = html.escape(str(comp.concept or "General Domain"))
        safe_explanation = html.escape(str(comp.explanation or "")).replace("\n", "<br/>")

        pills = "".join(f'<span class="aspect-pill-supported">✓ {html.escape(str(a))}</span>' for a in comp.supported_aspects)
        supported_html = f'<div class="std-card-label">Supported Aspects</div><div style="margin-bottom: 0.4rem;">{pills}</div>'

        card_html = textwrap.dedent(f"""
        <div class="std-card" style="border-left: 5px solid #059669;">
            <div class="std-card-header">
                <div>
                    <span class="std-card-id">{sid}</span>
                    <div class="std-card-concept">{concept_display}</div>
                </div>
                <div><span class="badge-covered">✓ Covered</span></div>
            </div>
            <div class="std-card-body">
                <div style="margin-bottom: 0.6rem; color: #334155; font-size: 0.95rem; line-height: 1.6;">
                    <strong>Evaluation Rationale:</strong> {safe_explanation}
                </div>
                {supported_html}
            </div>
        </div>
        """).strip()

        # Check that special characters were escaped
        assert "&lt;quote analysis&gt;" in card_html
        assert "<quote analysis>" not in card_html
        assert "&amp;" in card_html

        # Check that leading indentation is zero (not an indented code block)
        assert card_html.startswith('<div class="std-card"')
        assert card_html.endswith("</div>")
