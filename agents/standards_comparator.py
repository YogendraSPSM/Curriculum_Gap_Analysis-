"""Agent 2: Standards Comparator (Phase 4).

Compares mapped course evidence against target standard expectations.
Enforces the exact four coverage statuses:
  - Covered
  - Partially Covered
  - Gap
  - No Evidence Found

Applies deterministic triage (0 LLM tokens) for standards with no retrieved evidence,
and uses the shared LLM (via get_shared_llm()) to evaluate standards with evidence.
"""

from __future__ import annotations
import json
import logging
import re
from typing import Any, Dict, List, Optional, Union
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent_state import AgentState, CoverageStatus, EvaluationStatus, StandardComparison
from agents.llm_client import GeminiEvaluationError, get_shared_llm
import config

logger = logging.getLogger(__name__)


COMPARATOR_SYSTEM_PROMPT = """You are an expert Educational Standards Comparator for Curriculum Gap Analysis.
Your role is to rigorously compare retrieved course content against specific learning standards.

CORE EVALUATION PRINCIPLES:
1. Distinguish between three levels of standard specifications:
   - Core Standard Expectation: The essential competency, concept, or learning outcome stated by the official standard.
   - Boundary Statement Scope: The assessment limits, required depth, or developmental constraints.
   - Illustrative Examples: Representative examples introduced by phrases such as "e.g.", "for example", or parenthetical lists.
2. Treatment of Illustrative Examples:
   - Illustrative examples (such as surveys, sensors, spreadsheets, marble runs, specific programming constructs) are representative, non-mandatory illustrations of how a competency might be demonstrated.
   - They are NOT mandatory checklists. Equivalent computational learning activities that genuinely demonstrate the same underlying competency MUST be recognized.
   - For example: using a computer simulation to collect numerical data, record observations, and plot graphs genuinely demonstrates using computational tools to collect and organize data (such as in data collection standards), even if spreadsheets or physical sensors were not used.
   - Similarly: using in-code comments, project design worksheets, and planning guides genuinely demonstrates embedded or external documentation for a programming project, even if professional formal technical documentation was not produced.
3. Rigor and Evidence Grounding:
   - Do NOT award partial coverage merely because a related topic, keyword, or concept is mentioned in passing.
   - The course evidence must demonstrate that students actively engage with, practice, or execute the competency.
   - Every item in "supported_aspects" must correspond to an actual requirement demonstrated by the retrieved course evidence.
   - "missing_aspects" must identify the specific core expectations or boundary requirements that remain unmet.
4. Prohibition on Self-Referential Alignment Tables & Crosswalks:
   - Course syllabi and curriculum documents frequently include a "Standards Alignment Reference", crosswalk matrix, or mapping table asserting that certain standards are addressed.
   - A self-referential alignment table, standards matrix, or crosswalk is NOT evidence that a competency is taught or learned.
   - Do NOT treat the course's own standards-alignment reference table as proof that a learning requirement is taught.
   - Prioritise actual learning objectives, lesson activities, student tasks, worksheets, and assessments when evaluating coverage.
   - If the ONLY evidence retrieved for a standard is its listing in a standards alignment reference table, crosswalk, or index checklist (with no corresponding instructional activity, student practice, or assessment in the lessons), classify the standard as "Gap" (or "No Evidence Found"), because no instructional teaching or student learning has occurred.

CLASSIFICATION RULES:
Assign EXACTLY ONE of these four statuses:
1. "Covered": The retrieved course evidence thoroughly demonstrates all essential requirements and learning outcomes of the standard.
2. "Partially Covered": At least one meaningful core requirement is genuinely demonstrated by course activities, while other essential requirements, depth, or boundary constraints remain missing.
3. "Gap": Relevant course content was retrieved, but it is tangential, introductory-only, or does not demonstrate any meaningful core competency required by the standard.
4. "No Evidence Found": No relevant evidence exists in the course materials (reserved for genuine absence of content).

Rules:
- Base your judgment strictly on the provided course evidence. Do NOT extrapolate or assume unstated course material.
- Never grant "Covered" based merely on keyword overlap.
- Cite specific chunk IDs in cited_chunk_ids.
- Keep explanations concise, professional, and evidence-grounded.
"""


class LLMComparisonResponse(BaseModel):
    """Schema for individual standard comparative analysis."""
    standard_id: Optional[str] = None
    status: str = Field(description="Must be 'Covered', 'Partially Covered', or 'Gap'")
    explanation: str = Field(description="Clear explanation citing course evidence")
    supported_aspects: List[str] = Field(default_factory=list, description="Requirements met by evidence")
    missing_aspects: List[str] = Field(default_factory=list, description="Requirements not met")
    cited_chunk_ids: List[str] = Field(default_factory=list, description="Chunk IDs referenced")


def evaluate_single_standard(
    bundle: Union[StandardEvidenceBundle, Dict[str, Any]],
    llm: Optional[Any] = None
) -> StandardComparison:
    """Evaluate a single standard against its mapped evidence."""
    if hasattr(bundle, "model_dump"):
        b_dict = bundle.model_dump()
    elif isinstance(bundle, dict):
        b_dict = bundle
    else:
        b_dict = dict(bundle)

    sid = b_dict.get("standard_id")
    rid = b_dict.get("record_id", "rec_unknown")
    concept = b_dict.get("concept")
    subconcept = b_dict.get("subconcept")
    desc = b_dict.get("description", "")
    boundary = b_dict.get("boundary_statement")
    retrieval_status = b_dict.get("retrieval_status", "")
    evidence = b_dict.get("evidence_chunks", [])

    # 1. Error Validation: Infrastructure errors must never become "No Evidence Found"
    if retrieval_status == "ERROR":
        raise RuntimeError(
            f"Cannot evaluate standard '{sid or rid}': retrieval failed with infrastructure ERROR."
        )

    if retrieval_status not in (config.EVIDENCE_NO_MATCH_SENTINEL, "SUCCESS"):
        raise RuntimeError(
            f"Unexpected retrieval status '{retrieval_status}' for standard '{sid or rid}'. Infrastructure failure must be resolved."
        )

    # 2. Deterministic Triage: Legitimate No Relevant Evidence Found (0 LLM Tokens)
    if retrieval_status == config.EVIDENCE_NO_MATCH_SENTINEL or (retrieval_status == "SUCCESS" and not evidence):
        return StandardComparison(
            standard_id=sid,
            record_id=rid,
            concept=concept,
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.NO_EVIDENCE_FOUND.value,
            explanation="No relevant evidence was retrieved from the course materials. Coverage cannot be established.",
            supported_aspects=[],
            missing_aspects=[desc] if desc else [],
            cited_chunk_ids=[]
        )

    # 3. LLM Evaluation for standards with evidence
    model = llm or get_shared_llm()

    evidence_text_parts = []
    chunk_ids = []
    valid_chunk_ids = set()
    for idx, c in enumerate(evidence, start=1):
        cid = c.get("chunk_id", f"chunk_{idx}")
        chunk_ids.append(cid)
        valid_chunk_ids.add(cid)
        heading = c.get("section_heading", "Unknown Heading")
        page = c.get("page_number", 1)
        text = c.get("chunk_text", "").replace("\n", " ").strip()
        is_alignment = bool(re.search(
            r"standards?\s+alignment|alignment\s+reference|standards?\s+crosswalk|standards?\s+matrix",
            heading,
            re.IGNORECASE
        ))
        align_note = " [NOTE: Self-referential alignment reference table - not instructional evidence]" if is_alignment else ""
        evidence_text_parts.append(f"[{cid}] (Page {page}, Section: '{heading}'){align_note}:\n\"{text}\"")

    evidence_str = "\n\n".join(evidence_text_parts)

    user_prompt = f"""STANDARD TO EVALUATE:
- Standard ID: {sid or 'None'}
- Concept: {concept or 'General'} / {subconcept or 'None'}
- Core Expectation: {desc}
- Boundary Statement / Scope: {boundary or 'None specified'}

RETRIEVED COURSE EVIDENCE:
{evidence_str}

EVALUATION TASK:
1. Compare the retrieved evidence against the Core Expectation and Boundary Statement.
2. Distinguish core competencies from non-mandatory illustrative examples (prefixed with 'e.g.'). Credit equivalent computational activities that genuinely demonstrate the competency.
3. CRITICAL EVALUATION GUARDRAIL: Do NOT treat the course's own standards-alignment reference table, crosswalk, or syllabus matrix as proof that a learning requirement is taught. Prioritise actual learning objectives, lesson activities, student tasks, worksheets, and assessments when evaluating coverage. If retrieved evidence only shows a standard listed in an alignment reference table without substantive instructional evidence in the lessons, assign "Gap".
4. Assign EXACTLY ONE status: "Covered", "Partially Covered", or "Gap".
5. Explicitly list all supported aspects (requirements demonstrated by evidence) and missing aspects (unaddressed expectations or depth).
"""

    messages = [
        SystemMessage(content=COMPARATOR_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt)
    ]

    try:
        # If model supports invoke_structured, use it
        if hasattr(model, "invoke_structured"):
            llm_result: LLMComparisonResponse = model.invoke_structured(
                messages=messages,
                schema=LLMComparisonResponse
            )
            # Normalize status to exact 4 enum values
            status_val = llm_result.status
            if "covered" in status_val.lower() and "partially" not in status_val.lower():
                status_val = CoverageStatus.COVERED.value
            elif "partially" in status_val.lower():
                status_val = CoverageStatus.PARTIALLY_COVERED.value
            elif "gap" in status_val.lower():
                status_val = CoverageStatus.GAP.value
            else:
                status_val = CoverageStatus.NO_EVIDENCE_FOUND.value

            # Validate cited chunk IDs against evidence bundle provenance
            raw_cited = llm_result.cited_chunk_ids or []
            sanitized_chunks = [cid for cid in raw_cited if cid in valid_chunk_ids]
            if not sanitized_chunks and chunk_ids:
                sanitized_chunks = chunk_ids[:min(2, len(chunk_ids))]

            return StandardComparison(
                standard_id=sid,
                record_id=rid,
                concept=concept,
                evaluation_status=EvaluationStatus.COMPLETED.value,
                status=status_val,
                explanation=llm_result.explanation,
                supported_aspects=llm_result.supported_aspects,
                missing_aspects=llm_result.missing_aspects,
                cited_chunk_ids=sanitized_chunks
            )
        else:
            # Fallback for standard BaseChatModel
            resp = model.invoke(messages)
            raw = resp.content.strip()
            return StandardComparison(
                standard_id=sid,
                record_id=rid,
                concept=concept,
                evaluation_status=EvaluationStatus.COMPLETED.value,
                status=CoverageStatus.PARTIALLY_COVERED.value,
                explanation=raw[:300],
                supported_aspects=[],
                missing_aspects=[],
                cited_chunk_ids=chunk_ids[:min(2, len(chunk_ids))]
            )
    except Exception as e:
        logger.warning(
            f"Error during LLM comparison for standard {sid or rid}: {e}. "
            f"Recording as FAILED (incomplete evaluation) rather than false curriculum gap."
        )
        return StandardComparison(
            standard_id=sid,
            record_id=rid,
            concept=concept,
            evaluation_status=EvaluationStatus.FAILED.value,
            status=None,
            explanation=f"Evaluation incomplete due to model availability or API error: {str(e)}",
            supported_aspects=[],
            missing_aspects=[],
            cited_chunk_ids=[]
        )


def compare_standards_evidence(
    mapped_evidence: List[Dict[str, Any]],
    llm: Optional[Any] = None
) -> List[StandardComparison]:
    """Execute comparative analysis across all mapped standard bundles."""
    # Filter out parent grouping headings (e.g. 5.GR.C.5) whenever their subparts are present
    subpart_parents = {
        (b.get("standard_id") or "").split("(")[0]
        for b in mapped_evidence
        if (b.get("standard_id") or "") and "(" in (b.get("standard_id") or "") and (b.get("standard_id") or "").endswith(")")
    }
    if subpart_parents:
        mapped_evidence = [
            b for b in mapped_evidence
            if not (b.get("standard_id") and b.get("standard_id") in subpart_parents)
        ]

    results: List[StandardComparison] = []
    logger.info(f"Comparing {len(mapped_evidence)} standards against retrieved course evidence...")

    # Reuse shared LLM across all standard comparisons to avoid reinitialization overhead
    shared_model = llm or get_shared_llm()

    for bundle in mapped_evidence:
        comp = evaluate_single_standard(bundle, llm=shared_model)
        results.append(comp)

    logger.info(f"Comparison complete: {len(results)} standards evaluated.")
    return results


def standards_comparator_node(state: AgentState) -> Dict[str, Any]:
    """LangGraph node function for Agent 2: Standards Comparator."""
    mapped_evidence = state.get("mapped_evidence", [])
    if not mapped_evidence:
        return {
            "workflow_status": "FAILED",
            "errors": state.get("errors", []) + ["Standards Comparator: No mapped evidence found in state."]
        }

    try:
        shared_model = get_shared_llm()
        comparisons = compare_standards_evidence(mapped_evidence, llm=shared_model)
        return {
            "comparison_results": [c.model_dump() for c in comparisons],
            "workflow_status": "COMPARISON_DONE"
        }
    except Exception as e:
        logger.error(f"Standards Comparator node error: {e}", exc_info=True)
        return {
            "workflow_status": "FAILED",
            "errors": state.get("errors", []) + [f"Standards Comparator failure: {str(e)}"]
        }

