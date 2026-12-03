"""Atlas Project — Phase 6: Streamlit Frontend Application.

Connects the complete Atlas Curriculum Gap Analysis pipeline (Phases 1–5):
  - Phase 1: Local RAG Pipeline (PDF/Text Ingestion, BGE-M3 Embeddings, Local Qdrant)
  - Phase 2: Input Guardrails & Evidence Relevance Validation
  - Phase 3: Model Context Protocol (MCP) Client over local STDIO
  - Phase 4: Three-Agent LangGraph Crew (Content Mapper, Standards Comparator, Report Generator)
  - Phase 5: Export and Reporting Layer (Synchronized JSON & CSV Reports)

Visual Theme: Professional Navy-Blue, Dark-Blue, Light-Blue, and White Palette.
"""

from __future__ import annotations
import html
import logging
from pathlib import Path
import re
import textwrap
from typing import Any, Dict, List, Optional

import streamlit as st

import config
from agent_state import CoverageStatus, GapAnalysisReport
from agents_graph import run_curriculum_gap_analysis_sync
from rag.rag_pipeline import AtlasRAGPipeline
from reporting.exporter import export_report, sanitize_filename_component

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("atlas_frontend")

# ============================================================================
# Page Configuration
# ============================================================================
st.set_page_config(
    page_title="Curriculum Gap Analysis Crew",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# Custom CSS: Professional Navy / Dark-Blue / Light-Blue / White Palette
# ============================================================================
CUSTOM_CSS = """
<style>
    /* ── Global Typography and Background ── */
    .stApp {
        background-color: #F8FAFC;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        color: #0F172A;
        font-size: 15px;
        line-height: 1.6;
    }

    /* ── Hero Header ── */
    .hero-container {
        background: linear-gradient(135deg, #0F2557 0%, #1E3A8A 55%, #1D4ED8 100%);
        color: #FFFFFF;
        padding: 2.4rem 2.8rem;
        border-radius: 14px;
        box-shadow: 0 8px 24px -4px rgba(15, 37, 87, 0.22);
        margin-bottom: 2rem;
    }
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.03em;
        color: #FFFFFF;
        line-height: 1.25;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #BFDBFE;
        margin-top: 0.65rem;
        margin-bottom: 0;
        line-height: 1.65;
        max-width: 760px;
    }

    /* ── Section Cards ── */
    .section-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.8rem;
        box-shadow: 0 1px 4px 0 rgba(0, 0, 0, 0.04);
        margin-bottom: 1.5rem;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* ── Metric Cards ── */
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        border-radius: 10px;
        padding: 1.2rem 1rem;
        text-align: center;
        box-shadow: 0 1px 4px 0 rgba(0, 0, 0, 0.04);
    }
    .metric-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 0.4rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #0F172A;
    }

    /* ── Standard Cards (Coverage Matrix) ── */
    .std-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.04);
        transition: box-shadow 0.15s ease;
    }
    .std-card:hover {
        box-shadow: 0 4px 12px 0 rgba(0, 0, 0, 0.07);
    }
    .std-card-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        margin-bottom: 0.75rem;
        flex-wrap: wrap;
    }
    .std-card-id {
        font-size: 1.12rem;
        font-weight: 700;
        color: #1E3A8A;
    }
    .std-card-concept {
        font-size: 0.88rem;
        color: #475569;
        margin-top: 0.2rem;
    }
    .std-card-body {
        font-size: 0.95rem;
        color: #334155;
        line-height: 1.65;
    }
    .std-card-label {
        font-size: 0.82rem;
        font-weight: 700;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-top: 0.8rem;
        margin-bottom: 0.35rem;
    }

    /* ── Status Badges ── */
    .badge-covered {
        background-color: #ECFDF5;
        color: #059669;
        border: 1px solid #A7F3D0;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.84rem;
        font-weight: 700;
        display: inline-block;
        white-space: nowrap;
    }
    .badge-partial {
        background-color: #FFFBEB;
        color: #D97706;
        border: 1px solid #FDE68A;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.84rem;
        font-weight: 700;
        display: inline-block;
        white-space: nowrap;
    }
    .badge-gap {
        background-color: #FEF2F2;
        color: #DC2626;
        border: 1px solid #FECACA;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.84rem;
        font-weight: 700;
        display: inline-block;
        white-space: nowrap;
    }
    .badge-no-evidence {
        background-color: #F1F5F9;
        color: #475569;
        border: 1px solid #CBD5E1;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.84rem;
        font-weight: 700;
        display: inline-block;
        white-space: nowrap;
    }
    .badge-failed {
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #F87171;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.84rem;
        font-weight: 700;
        display: inline-block;
        white-space: nowrap;
    }

    /* ── Priority Badges ── */
    .priority-high {
        background-color: #FEF2F2;
        color: #DC2626;
        font-weight: 700;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        border: 1px solid #FCA5A5;
        font-size: 0.82rem;
    }
    .priority-medium {
        background-color: #FFFBEB;
        color: #D97706;
        font-weight: 700;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        border: 1px solid #FCD34D;
        font-size: 0.82rem;
    }
    .priority-low {
        background-color: #EFF6FF;
        color: #2563EB;
        font-weight: 700;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        border: 1px solid #93C5FD;
        font-size: 0.82rem;
    }

    /* ── Effort Badges ── */
    .effort-badge {
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .effort-low {
        background-color: #ECFDF5;
        color: #059669;
        border: 1px solid #A7F3D0;
    }
    .effort-medium {
        background-color: #FFFBEB;
        color: #D97706;
        border: 1px solid #FDE68A;
    }
    .effort-high {
        background-color: #FEF2F2;
        color: #DC2626;
        border: 1px solid #FECACA;
    }

    /* ── Aspect & Topic Pills ── */
    .aspect-pill-supported {
        background-color: #ECFDF5;
        color: #065F46;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        font-size: 0.82rem;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
        display: inline-block;
        border: 1px solid #D1FAE5;
        line-height: 1.4;
    }
    .aspect-pill-missing {
        background-color: #FEF2F2;
        color: #991B1B;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        font-size: 0.82rem;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
        display: inline-block;
        border: 1px solid #FEE2E2;
        line-height: 1.4;
    }
    .topic-pill {
        background-color: #EFF6FF;
        color: #1E40AF;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        font-size: 0.82rem;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
        display: inline-block;
        border: 1px solid #DBEAFE;
        line-height: 1.4;
    }
    .std-code-pill {
        background-color: #EFF6FF;
        color: #1E3A8A;
        padding: 0.22rem 0.55rem;
        border-radius: 4px;
        font-size: 0.82rem;
        font-weight: 600;
        font-family: "SF Mono", SFMono-Regular, Consolas, "Liberation Mono", Menlo, monospace;
        display: inline-block;
        border: 1px solid #BFDBFE;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }

    /* ── Gap Card (Prioritized Gaps) ── */
    .gap-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #DC2626;
        border-radius: 10px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.04);
    }
    .gap-card-partial {
        border-left-color: #D97706;
    }

    /* ── Recommendation Card ── */
    .rec-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #2563EB;
        border-radius: 10px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.04);
    }

    /* ── Evidence & Provenance Card ── */
    .evidence-note {
        background-color: #F8FAFC;
        border: 1px dashed #CBD5E1;
        padding: 0.85rem 1rem;
        border-radius: 6px;
        font-size: 0.85rem;
        color: #475569;
    }
    .chunk-id-tag {
        background-color: #F1F5F9;
        color: #334155;
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        font-size: 0.78rem;
        font-family: "SF Mono", SFMono-Regular, Consolas, "Liberation Mono", Menlo, monospace;
        display: inline-block;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
        border: 1px solid #CBD5E1;
    }

    /* ── Action Buttons ── */
    div.stButton > button:first-child {
        background-color: #1E3A8A;
        color: #FFFFFF;
        font-weight: 600;
        font-size: 0.95rem;
        border: none;
        border-radius: 8px;
        padding: 0.65rem 1.4rem;
        transition: background-color 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #1D4ED8;
        color: #FFFFFF;
    }

    /* ── Download Buttons ── */
    div.stDownloadButton > button:first-child {
        background-color: #EFF6FF;
        color: #1E3A8A;
        border: 1px solid #BFDBFE;
        font-weight: 600;
        font-size: 0.9rem;
        border-radius: 8px;
        padding: 0.55rem 1.2rem;
        transition: all 0.2s ease;
        width: 100%;
    }
    div.stDownloadButton > button:first-child:hover {
        background-color: #DBEAFE;
        color: #1E3A8A;
        border-color: #93C5FD;
    }

    /* ── Divider ── */
    .subtle-divider {
        margin: 1.2rem 0;
        border: none;
        border-top: 1px solid #E2E8F0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================================
# Cached Pipeline Singleton (Loads BGE-M3 into memory once)
# ============================================================================
@st.cache_resource(show_spinner=False)
def get_rag_pipeline() -> AtlasRAGPipeline:
    """Initialize and cache the AtlasRAGPipeline singleton."""
    return AtlasRAGPipeline()


# ============================================================================
# Session State Initialization
# ============================================================================
if "course_id" not in st.session_state:
    st.session_state.course_id = ""
if "analysis_report" not in st.session_state:
    st.session_state.analysis_report = None
if "export_files" not in st.session_state:
    st.session_state.export_files = None
if "last_error" not in st.session_state:
    st.session_state.last_error = None
if "indexing_summary" not in st.session_state:
    st.session_state.indexing_summary = None


# ============================================================================
# Helper Functions
# ============================================================================
def render_status_badge(status: Optional[str]) -> str:
    """Return HTML badge corresponding to coverage classifications or failed evaluation."""
    if not status or status == "FAILED":
        return '<span class="badge-failed">⚠ Incomplete / Failed</span>'
    if status == CoverageStatus.COVERED.value:
        return f'<span class="badge-covered">✓ {status}</span>'
    elif status == CoverageStatus.PARTIALLY_COVERED.value:
        return f'<span class="badge-partial">⚠ {status}</span>'
    elif status == CoverageStatus.GAP.value:
        return f'<span class="badge-gap">✗ {status}</span>'
    else:
        return f'<span class="badge-no-evidence">∅ {status}</span>'


def render_priority_badge(priority: str) -> str:
    """Return HTML badge for gap priority."""
    p_lower = priority.lower()
    if p_lower == "high":
        return f'<span class="priority-high">{priority} Priority</span>'
    elif p_lower == "medium":
        return f'<span class="priority-medium">{priority} Priority</span>'
    else:
        return f'<span class="priority-low">{priority} Priority</span>'


def render_effort_badge(effort: str) -> str:
    """Return HTML badge for estimated effort level."""
    e_lower = effort.lower()
    if e_lower == "high":
        return f'<span class="effort-badge effort-high">High Effort</span>'
    elif e_lower == "medium":
        return f'<span class="effort-badge effort-medium">Medium Effort</span>'
    else:
        return f'<span class="effort-badge effort-low">Low Effort</span>'


def _border_color_for_status(status: Optional[str]) -> str:
    """Return a left-border colour for a standard card based on its status."""
    if not status or status == "FAILED":
        return "#EF4444"
    if status == CoverageStatus.COVERED.value:
        return "#059669"
    elif status == CoverageStatus.PARTIALLY_COVERED.value:
        return "#D97706"
    elif status == CoverageStatus.GAP.value:
        return "#DC2626"
    return "#64748B"


def render_html(html_str: str) -> None:
    """Safely render HTML without markdown parser treating leading indentation as code blocks."""
    dedented = textwrap.dedent(html_str).strip()
    if hasattr(st, "html"):
        st.html(dedented)
    else:
        st.markdown(dedented, unsafe_allow_html=True)


# ============================================================================
# Hero Header — Clean, professional, user-friendly
# ============================================================================
st.markdown(
    """
    <div class="hero-container">
        <h1 class="hero-title">🎓 Curriculum Gap Analysis Crew</h1>
        <p class="hero-subtitle">
            Autonomous multi-agent intelligence that analyzes curriculum documents against target learning standards,
            identifies coverage gaps, and generates pedagogical recommendations to strengthen educational programmes.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# Display error banner if previous execution recorded an error
if st.session_state.last_error:
    st.error(f"Analysis Error: {st.session_state.last_error}")


# ============================================================================
# Section 1: User Input & Pipeline Configuration
# ============================================================================
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-header">📁 Setup Analysis & Ingest Documents</div>', unsafe_allow_html=True)

col_course_id, col_filler = st.columns([2, 3])
with col_course_id:
    input_course_id = st.text_input(
        "Course Identifier (Required)",
        value=st.session_state.course_id or "Intro-CS-101",
        placeholder="e.g. CS-101, Grade5-Science, Data-Structures"
    ).strip()

st.markdown('<hr class="subtle-divider" />', unsafe_allow_html=True)

col_course, col_standards = st.columns(2)

# Course Content Input Section
with col_course:
    st.markdown("#### 1. Existing Course Content")
    course_mode = st.radio(
        "Select Course Input Method:",
        ["Upload Course PDF", "Paste Course Content / Syllabus"],
        key="course_input_mode",
        horizontal=True
    )

    uploaded_course_file = None
    pasted_course_text = ""

    if course_mode == "Upload Course PDF":
        uploaded_course_file = st.file_uploader(
            "Upload Course Document (PDF)",
            type=["pdf"],
            key="course_pdf_uploader",
            help="Upload your course syllabus, lecture materials, or textbook excerpt."
        )
    else:
        pasted_course_text = st.text_area(
            "Paste Course Text",
            height=200,
            placeholder="Paste syllabus text, lesson outlines, or course modules here...",
            key="course_text_area"
        )

# Target Standards Input Section
with col_standards:
    st.markdown("#### 2. Target Standards Framework")
    standards_mode = st.radio(
        "Select Standards Input Method:",
        ["Upload Standards PDF", "Paste Standards Records"],
        key="standards_input_mode",
        horizontal=True
    )

    uploaded_standards_file = None
    pasted_standards_text = ""

    if standards_mode == "Upload Standards PDF":
        uploaded_standards_file = st.file_uploader(
            "Upload Standards Document (PDF)",
            type=["pdf"],
            key="standards_pdf_uploader",
            help="Upload educational standards PDF (e.g. CSTA, state CS standards, NGSS)."
        )
    else:
        pasted_standards_text = st.text_area(
            "Paste Standards Text",
            height=200,
            placeholder="Paste standard statements, codes, and learning objectives here...",
            key="standards_text_area"
        )

# Action Buttons
col_run, col_reset, col_space = st.columns([1.5, 1, 3])
with col_run:
    run_btn = st.button("🚀 Run Curriculum Gap Analysis", use_container_width=True)
with col_reset:
    reset_btn = st.button("↺ Reset Setup", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)


# ============================================================================
# Action Handlers
# ============================================================================
if reset_btn:
    st.session_state.course_id = ""
    st.session_state.analysis_report = None
    st.session_state.export_files = None
    st.session_state.last_error = None
    st.session_state.indexing_summary = None
    st.rerun()

if run_btn:
    # 1. Validate Course ID
    clean_course_id = sanitize_filename_component(input_course_id)
    if not clean_course_id:
        st.error("Please enter a valid Course Identifier before running analysis.")
        st.stop()
    st.session_state.course_id = clean_course_id

    # 2. Validate Course Input Presence
    has_course_doc = (course_mode == "Upload Course PDF" and uploaded_course_file is not None) or (
        course_mode != "Upload Course PDF" and bool(pasted_course_text.strip())
    )
    if not has_course_doc:
        st.error("Please provide existing course content (upload a PDF or paste text).")
        st.stop()

    # 3. Validate Standards Input Presence
    has_standards_doc = (standards_mode == "Upload Standards PDF" and uploaded_standards_file is not None) or (
        standards_mode != "Upload Standards PDF" and bool(pasted_standards_text.strip())
    )
    if not has_standards_doc:
        st.error("Please provide target educational standards (upload a PDF or paste text).")
        st.stop()

    # Clear previous report and errors during execution
    st.session_state.last_error = None
    st.session_state.analysis_report = None
    st.session_state.export_files = None

    # Pipeline Execution with Status Progress
    with st.status("Executing Curriculum Gap Analysis Workflow...", expanded=True) as status_box:
        try:
            pipeline = get_rag_pipeline()

            # -----------------------------------------------------------------
            # Step A: Ingest Course Content (Phase 1 RAG & Phase 2 Guardrails)
            # -----------------------------------------------------------------
            status_box.write("Step 1/4: Ingesting and indexing course content into local vector database...")
            if course_mode == "Upload Course PDF":
                clean_filename = sanitize_filename_component(Path(uploaded_course_file.name).stem) + ".pdf"
                course_dest = config.UPLOADS_DIR / f"{clean_course_id}_{clean_filename}"
                course_dest.write_bytes(uploaded_course_file.getbuffer())

                index_res = pipeline.index_course_document(
                    source=course_dest,
                    course_id=clean_course_id,
                    filename=uploaded_course_file.name,
                    is_pasted=False
                )
            else:
                index_res = pipeline.index_course_document(
                    source=pasted_course_text,
                    course_id=clean_course_id,
                    filename=f"{clean_course_id}_pasted_content.txt",
                    is_pasted=True
                )

            if index_res.get("status") == "rejected":
                raise ValueError(f"Course Content Guardrail Rejection: {index_res.get('error')}")

            chunks_indexed = index_res.get("chunks_indexed", 0)
            status_box.write(f"✓ Course content processed ({chunks_indexed} chunks indexed).")

            # -----------------------------------------------------------------
            # Step B: Parse Standards & Update Active Cache
            # -----------------------------------------------------------------
            status_box.write("Step 2/4: Parsing standards framework & updating active cache...")
            if standards_mode == "Upload Standards PDF":
                clean_std_filename = sanitize_filename_component(Path(uploaded_standards_file.name).stem) + ".pdf"
                std_dest = config.UPLOADS_DIR / f"std_{clean_std_filename}"
                std_dest.write_bytes(uploaded_standards_file.getbuffer())

                parse_res = pipeline.parse_standards(
                    source=std_dest,
                    filename=uploaded_standards_file.name,
                    is_pasted=False
                )
            else:
                parse_res = pipeline.parse_standards(
                    source=pasted_standards_text,
                    filename="pasted_standards.txt",
                    is_pasted=True
                )

            if parse_res.total_parsed == 0 or not parse_res.standards:
                err_detail = (
                    parse_res.unparsed_blocks[0].get("error")
                    if parse_res.unparsed_blocks and isinstance(parse_res.unparsed_blocks[0], dict)
                    else "No valid standards could be extracted from the provided input."
                )
                raise ValueError(f"Standards Parsing Failure: {err_detail}")

            total_parsed = parse_res.total_parsed
            active_standards_dicts = [s.model_dump() for s in parse_res.standards]
            status_box.write(f"✓ Standards framework parsed ({total_parsed} standards active).")

            # -----------------------------------------------------------------
            # Step C: Execute Three-Agent LangGraph Crew (Phases 3 & 4)
            # -----------------------------------------------------------------
            status_box.write("Step 3/4: Executing Multi-Agent Analysis (Content Mapping -> Gap Evaluation -> Synthesis)...")
            report = run_curriculum_gap_analysis_sync(
                course_id=clean_course_id,
                active_standards=active_standards_dicts,
                pipeline=pipeline
            )
            status_box.write(f"✓ Multi-agent analysis complete ({report.total_standards} standards evaluated).")

            # -----------------------------------------------------------------
            # Step D: Generate JSON and CSV Reports (Phase 5)
            # -----------------------------------------------------------------
            status_box.write("Step 4/4: Serializing synchronized JSON and CSV reports...")
            export_paths = export_report(report)
            status_box.write("✓ Reports generated successfully.")

            # Store in session state
            st.session_state.analysis_report = report
            st.session_state.export_files = export_paths
            st.session_state.indexing_summary = index_res

            status_box.update(
                label="✓ Curriculum Gap Analysis Completed Successfully!",
                state="complete",
                expanded=False
            )

        except Exception as e:
            logger.error(f"Frontend execution error: {e}", exc_info=True)
            st.session_state.last_error = str(e)
            status_box.update(
                label=f"✗ Pipeline Failed: {str(e)}",
                state="error",
                expanded=True
            )
            st.stop()

    st.rerun()


# ============================================================================
# Section 2: Results Dashboard (Rendered when report is available)
# ============================================================================
report: Optional[GapAnalysisReport] = st.session_state.analysis_report

if report is not None:
    # ── Executive Dashboard Card ──
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-header">📊 Analysis Results — {report.course_id}</div>',
        unsafe_allow_html=True
    )

    # Incomplete analysis alert if any evaluation failed
    if getattr(report, "is_incomplete", False) or getattr(report, "failed_count", 0) > 0:
        st.warning(
            f"⚠️ **Analysis Incomplete:** {report.failed_count} standard(s) could not be evaluated due to model or API capacity issues. "
            f"Coverage ({report.coverage_percentage:.1f}%) is computed strictly across the {report.evaluated_count} successfully evaluated standards. "
            "Incomplete standards are retained in the matrix below but excluded from gap counts and recommendations."
        )

    # ── Row 1: Headline Metrics ──
    r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
    with r1_c1:
        render_html(
            f"""
            <div class="metric-card" style="border-top-color: #2563EB;">
                <div class="metric-label">Overall Coverage</div>
                <div class="metric-value" style="color: #2563EB;">{report.coverage_percentage:.1f}%</div>
            </div>
            """
        )
    with r1_c2:
        render_html(
            f"""
            <div class="metric-card" style="border-top-color: #1E3A8A;">
                <div class="metric-label">Total Standards</div>
                <div class="metric-value">{report.total_standards}</div>
            </div>
            """
        )
    with r1_c3:
        render_html(
            f"""
            <div class="metric-card" style="border-top-color: #0284C7;">
                <div class="metric-label">Successfully Evaluated</div>
                <div class="metric-value" style="color: #0284C7;">{getattr(report, 'evaluated_count', report.total_standards)}</div>
            </div>
            """
        )
    with r1_c4:
        failed_cnt = getattr(report, 'failed_count', 0)
        failed_color = "#DC2626" if failed_cnt > 0 else "#64748B"
        render_html(
            f"""
            <div class="metric-card" style="border-top-color: {failed_color};">
                <div class="metric-label">Incomplete / Failed</div>
                <div class="metric-value" style="color: {failed_color};">{failed_cnt}</div>
            </div>
            """
        )

    st.markdown("<div style='margin-top: 0.8rem;'></div>", unsafe_allow_html=True)

    # ── Row 2: Status Breakdown ──
    r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
    with r2_c1:
        render_html(
            f"""
            <div class="metric-card" style="border-top-color: #059669;">
                <div class="metric-label">Covered</div>
                <div class="metric-value" style="color: #059669;">{report.covered_count}</div>
            </div>
            """
        )
    with r2_c2:
        render_html(
            f"""
            <div class="metric-card" style="border-top-color: #D97706;">
                <div class="metric-label">Partially Covered</div>
                <div class="metric-value" style="color: #D97706;">{report.partially_covered_count}</div>
            </div>
            """
        )
    with r2_c3:
        render_html(
            f"""
            <div class="metric-card" style="border-top-color: #EA580C;">
                <div class="metric-label">Gaps (Insufficient)</div>
                <div class="metric-value" style="color: #EA580C;">{report.gap_count}</div>
            </div>
            """
        )
    with r2_c4:
        render_html(
            f"""
            <div class="metric-card" style="border-top-color: #64748B;">
                <div class="metric-label">No Evidence Found</div>
                <div class="metric-value" style="color: #64748B;">{report.no_evidence_count}</div>
            </div>
            """
        )

    # Progress bar for overall coverage
    st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
    st.progress(min(max(report.coverage_percentage / 100.0, 0.0), 1.0))

    # ── Download Report Actions ──
    st.markdown('<hr class="subtle-divider" />', unsafe_allow_html=True)
    export_paths = st.session_state.export_files

    if export_paths and export_paths.get("json") and export_paths.get("csv"):
        json_file = Path(export_paths["json"])
        csv_file = Path(export_paths["csv"])

        col_dl_json, col_dl_csv, col_meta = st.columns([1.5, 1.5, 3])

        with col_dl_json:
            if json_file.exists():
                with open(json_file, "rb") as f:
                    st.download_button(
                        label="⬇ Download Complete JSON Report",
                        data=f,
                        file_name=json_file.name,
                        mime="application/json",
                        key="btn_dl_json"
                    )

        with col_dl_csv:
            if csv_file.exists():
                with open(csv_file, "rb") as f:
                    st.download_button(
                        label="⬇ Download Detailed CSV Report",
                        data=f,
                        file_name=csv_file.name,
                        mime="text/csv",
                        key="btn_dl_csv"
                    )

        with col_meta:
            st.caption(f"Report Generated: {report.generated_at}")

    st.markdown('</div>', unsafe_allow_html=True)

    # ================================================================
    # Interactive Multi-Tab Exploration
    # ================================================================
    tab_matrix, tab_gaps, tab_recs, tab_evidence = st.tabs([
        "📋 Coverage Matrix",
        "🎯 Prioritized Gaps",
        "💡 Recommendations",
        "🔍 Evidence & Provenance"
    ])

    # ----------------------------------------------------------------
    # Tab 1: Coverage Matrix — Clean, full-width cards, zero duplication
    # ----------------------------------------------------------------
    with tab_matrix:
        st.markdown("### Standard-by-Standard Coverage Matrix")
        st.caption("Each evaluated standard is presented in a full-width card detailing its coverage classification, rationale, and specific requirements.")

        col_filter_status, col_search = st.columns([2, 3])
        with col_filter_status:
            status_filter = st.selectbox(
                "Filter by Coverage Status:",
                ["All Statuses", "Covered", "Partially Covered", "Gap", "No Evidence Found", "Failed / Incomplete"],
                key="matrix_status_filter"
            )
        with col_search:
            search_query = st.text_input(
                "Search Standards (ID, title, description):",
                placeholder="Search standard ID, concept, or keywords...",
                key="matrix_search_box"
            ).strip().lower()

        filtered_comparisons = []
        for c in report.coverage_matrix:
            is_failed = getattr(c, "evaluation_status", "COMPLETED") == "FAILED"
            if status_filter == "Failed / Incomplete":
                if not is_failed:
                    continue
            elif status_filter != "All Statuses":
                if is_failed or c.status != status_filter:
                    continue
            if search_query:
                combined_text = f"{c.standard_id or ''} {c.record_id} {c.title or ''} {c.concept or ''} {c.explanation}".lower()
                if search_query not in combined_text:
                    continue
            filtered_comparisons.append(c)

        st.caption(f"Displaying {len(filtered_comparisons)} of {len(report.coverage_matrix)} evaluated standards.")

        for idx, comp in enumerate(filtered_comparisons, start=1):
            sid_raw = comp.standard_id or comp.title or comp.concept or "Standard"
            sid = html.escape(str(sid_raw))
            title_display = f" — {html.escape(str(comp.title))}" if comp.title and comp.title != sid_raw else ""
            is_failed = getattr(comp, "evaluation_status", "COMPLETED") == "FAILED"
            status_val = "FAILED" if is_failed else comp.status
            status_html = render_status_badge(status_val)
            border_color = _border_color_for_status(status_val)
            concept_display = html.escape(str(comp.concept or "General Domain"))
            safe_explanation = html.escape(str(comp.explanation or "")).replace("\n", "<br/>")

            if is_failed:
                card_html = f"""
                <div class="std-card" style="border-left: 5px solid {border_color};">
                    <div class="std-card-header">
                        <div>
                            <span class="std-card-id">{sid}{title_display}</span>
                            <div class="std-card-concept">{concept_display}</div>
                        </div>
                        <div>{status_html}</div>
                    </div>
                    <div class="std-card-body">
                        <div style="color: #991B1B; background-color: #FEF2F2; border: 1px solid #FECACA; padding: 0.75rem 1rem; border-radius: 6px;">
                            <strong>Evaluation Incomplete:</strong> {safe_explanation}
                        </div>
                    </div>
                </div>
                """
            else:
                supported_html = ""
                if comp.supported_aspects:
                    pills = "".join(f'<span class="aspect-pill-supported">✓ {html.escape(str(a))}</span>' for a in comp.supported_aspects)
                    supported_html = f"""
                    <div class="std-card-label">Supported Aspects</div>
                    <div style="margin-bottom: 0.4rem;">{pills}</div>
                    """

                missing_html = ""
                if comp.missing_aspects:
                    pills = "".join(f'<span class="aspect-pill-missing">✗ {html.escape(str(a))}</span>' for a in comp.missing_aspects)
                    missing_html = f"""
                    <div class="std-card-label">Missing Requirements</div>
                    <div style="margin-bottom: 0.4rem;">{pills}</div>
                    """

                card_html = f"""
                <div class="std-card" style="border-left: 5px solid {border_color};">
                    <div class="std-card-header">
                        <div>
                            <span class="std-card-id">{sid}{title_display}</span>
                            <div class="std-card-concept">{concept_display}</div>
                        </div>
                        <div>{status_html}</div>
                    </div>
                    <div class="std-card-body">
                        <div style="margin-bottom: 0.6rem; color: #334155; font-size: 0.95rem; line-height: 1.6;">
                            <strong>Evaluation Rationale:</strong> {safe_explanation}
                        </div>
                        {supported_html}
                        {missing_html}
                    </div>
                </div>
                """

            render_html(card_html)

    # ----------------------------------------------------------------
    # Tab 2: Prioritized Gaps
    # ----------------------------------------------------------------
    with tab_gaps:
        st.markdown("### Pedagogically Prioritized Curriculum Gaps")
        st.caption("Standards that are missing or only partially addressed in course materials, ranked by pedagogical urgency.")

        priority_filter = st.selectbox(
            "Filter Gaps by Priority:",
            ["All Priorities", "High", "Medium", "Low"],
            key="gap_priority_filter"
        )

        filtered_gaps = [
            g for g in report.prioritized_gaps
            if priority_filter == "All Priorities" or g.priority.lower() == priority_filter.lower()
        ]

        if not filtered_gaps:
            st.info("No curriculum gaps matching the selected priority filter.")
        else:
            st.caption(f"Showing {len(filtered_gaps)} identified curriculum gap(s).")
            for gap in filtered_gaps:
                p_badge = render_priority_badge(gap.priority)

                # Determine card accent: amber for partially covered, crimson for full gap
                gap_card_class = "gap-card"
                for c in report.coverage_matrix:
                    matched_id = c.standard_id or c.record_id
                    if matched_id == gap.standard_id and c.status == CoverageStatus.PARTIALLY_COVERED.value:
                        gap_card_class = "gap-card gap-card-partial"
                        break

                missing_html = ""
                if gap.missing_aspects:
                    missing_pills = "".join(f'<span class="aspect-pill-missing">✗ {html.escape(str(a))}</span>' for a in gap.missing_aspects)
                    missing_html = f"""
                    <div class="std-card-label">Missing Competencies</div>
                    <div style="margin-bottom: 0.3rem;">{missing_pills}</div>
                    """
                else:
                    missing_html = '<div style="color: #64748B; font-size: 0.9rem; margin-top: 0.4rem;">Full standard expectations are not addressed.</div>'

                gap_id = html.escape(str(gap.standard_id or ''))
                gap_rationale = html.escape(str(gap.pedagogical_rationale or '')).replace("\n", "<br/>")

                gap_html = f"""
                <div class="{gap_card_class}">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem; flex-wrap: wrap; gap: 0.5rem;">
                        <span class="std-card-id">{gap_id}</span>
                        {p_badge}
                    </div>
                    <div style="color: #334155; font-size: 0.95rem; line-height: 1.6; margin-bottom: 0.5rem;">
                        <strong>Pedagogical Rationale:</strong> {gap_rationale}
                    </div>
                    {missing_html}
                </div>
                """
                render_html(gap_html)

    # ----------------------------------------------------------------
    # Tab 3: Actionable Recommendations
    # ----------------------------------------------------------------
    with tab_recs:
        st.markdown("### Actionable Curriculum Recommendations")
        st.caption("Concrete, instructional enhancements to remediate identified gaps, with estimated effort levels and topic outlines.")

        if not report.recommendations:
            st.info("No recommendations required. All evaluated standards are sufficiently covered.")
        else:
            for rec in report.recommendations:
                effort_html = render_effort_badge(rec.estimated_effort)

                rec_id = html.escape(str(rec.recommendation_id or ''))
                rec_title = html.escape(str(rec.title or ''))
                rec_plan = html.escape(str(rec.action_plan or '')).replace("\n", "<br/>")

                # Target standards badges
                target_pills = "".join(f'<span class="std-code-pill">{html.escape(str(s))}</span>' for s in rec.target_standards)

                # Suggested topics badges
                topics_section = ""
                if rec.suggested_topics:
                    topic_pills = "".join(f'<span class="topic-pill">{html.escape(str(t))}</span>' for t in rec.suggested_topics)
                    topics_section = f"""
                    <div style="margin-top: 0.6rem;">
                        <div class="std-card-label" style="margin-top: 0;">Suggested Topics</div>
                        <div>{topic_pills}</div>
                    </div>
                    """

                rec_html = f"""
                <div class="rec-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem; flex-wrap: wrap; gap: 0.5rem;">
                        <span style="font-weight: 700; font-size: 1.1rem; color: #1E3A8A;">{rec_id}: {rec_title}</span>
                        {effort_html}
                    </div>
                    <div style="color: #334155; font-size: 0.95rem; line-height: 1.65; margin-bottom: 0.8rem;">
                        <strong>Action Plan:</strong> {rec_plan}
                    </div>
                    <div>
                        <div class="std-card-label" style="margin-top: 0;">Target Standards</div>
                        <div>{target_pills}</div>
                    </div>
                    {topics_section}
                </div>
                """
                render_html(rec_html)

    # ----------------------------------------------------------------
    # Tab 4: Evidence & Provenance Traceability
    # ----------------------------------------------------------------
    with tab_evidence:
        st.markdown("### Evidence & Provenance Traceability")
        st.caption("Inspect retrieved course content passages cited as evidence, preserving complete auditability back to source documents.")

        # Collect all cited chunk IDs from coverage matrix
        cited_cids = {cid for comp in report.coverage_matrix for cid in comp.cited_chunk_ids}

        if not cited_cids:
            st.info("No supporting evidence chunks were cited across the analyzed standards.")
        else:
            st.markdown(f"**{len(cited_cids)} distinct course content chunks** are cited across the full evaluation.")

        for comp in report.coverage_matrix:
            sid = html.escape(str(comp.standard_id or comp.title or comp.concept or "Standard"))
            title_display = f" — {html.escape(str(comp.title))}" if comp.title and comp.title != sid else ""
            status_html = render_status_badge(comp.status)
            has_evidence = bool(comp.cited_chunk_ids)

            label = f"[{sid}]{title_display} • Status: {comp.status or 'Incomplete'} ({len(comp.cited_chunk_ids)} chunk citations)"
            with st.expander(label, expanded=has_evidence):
                if has_evidence:
                    chunk_tags = "".join(
                        f'<span class="chunk-id-tag">{html.escape(str(cid))}</span>' for cid in comp.cited_chunk_ids
                    )
                    render_html(f"""
                    <div class="std-card-label">Referenced Chunk IDs ({len(comp.cited_chunk_ids)})</div>
                    <div style="margin-bottom: 0.8rem;">{chunk_tags}</div>
                    """)
                    st.markdown(f"**How Evidence Grounded the Evaluation:** {comp.explanation}")

                    if comp.supported_aspects:
                        render_html('<div class="std-card-label">Aspects Confirmed by Evidence</div>')
                        pills = "".join(f'<span class="aspect-pill-supported">✓ {html.escape(str(a))}</span>' for a in comp.supported_aspects)
                        render_html(f'<div style="margin-bottom: 0.4rem;">{pills}</div>')
                else:
                    st.markdown(f"**Evaluation Finding:** {comp.explanation}")
                    st.caption("No course content passages were cited for this standard.")

                render_html("""
                <div class="evidence-note" style="margin-top: 0.8rem;">
                    <em>For full passage text, source pages, and dense vector similarity scores, refer to the exported JSON or CSV report files.</em>
                </div>
                """)
