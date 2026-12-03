"""Agent 3: Report Generator (Phase 4).

Synthesizes comparison outputs into a comprehensive, actionable Curriculum Gap Analysis Report:
1. Aggregates coverage counts and calculates exact coverage percentage.
2. Identifies curriculum gaps (Partially Covered, Gap, No Evidence Found).
3. Prioritizes identified gaps as High, Medium, or Low using pedagogical reasoning.
4. Generates actionable curriculum recommendations directly tied to the identified gaps.
5. Produces the final validated GapAnalysisReport Pydantic object.
"""

from __future__ import annotations
from datetime import datetime, timezone
import json
import logging
from typing import Any, Dict, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import config
from agent_state import (
    AgentState,
    CoverageStatus,
    CurriculumRecommendation,
    EvaluationStatus,
    GapAnalysisReport,
    PrioritizedGap,
    StandardComparison,
)
from agents.llm_client import get_shared_llm

logger = logging.getLogger(__name__)

# Dedicated output token budget for Report Generator to accommodate multi-gap synthesis
REPORT_GENERATOR_MAX_TOKENS: int = 4096

REPORT_GENERATOR_SYSTEM_PROMPT = """You are an expert Educational Curriculum Architect and Gap Analysis Specialist.
Your task is to analyze curriculum evaluation results against target learning standards and synthesize:
1. Pedagogically prioritized gaps (High, Medium, or Low priority).
   - High Priority: Core foundational omissions, security/privacy models (e.g. CIA triad), hardware architecture, or prerequisite algorithmic competencies with major omissions.
   - Medium Priority: Applied competencies requiring targeted depth, data investigations, or documentation routines.
   - Low Priority: Specialized enrichments or minor boundary constraints.
   - Provide a distinct, actionable pedagogical_rationale for each standard explaining why it matters for student learning progression.
2. Actionable curriculum recommendations directly targeting the identified gaps.
   - Group related standards into modular instructional recommendations by concept strand or curricular unit (typically 3 to 6 cohesive recommendations).
   - Every recommendation MUST target specific standard IDs from the identified gaps, and ALL non-covered standards must be accounted for across the recommendations.
   - Avoid generic recommendation titles such as "Develop Core Instructional Modules" without explaining what those modules should teach.
   - Title must be concrete and descriptive of the curriculum unit (e.g., "Develop Computing Systems Architecture and Cybersecurity Modules", "Expand Data Science Investigations, Variability Analysis, and Data Privacy").
   - Action plan must give clear, actionable instructional steps for teachers and curriculum designers.
   - Include specific suggested_topics for each recommendation and a reasonable estimated_effort ("Low", "Medium", or "High").
"""


class ReportSynthesisSchema(BaseModel):
    """Schema for LLM report synthesis response."""
    prioritized_gaps: List[PrioritizedGap] = Field(
        default_factory=list,
        description="Prioritized list of standards with gaps or partial coverage"
    )
    recommendations: List[CurriculumRecommendation] = Field(
        default_factory=list,
        description="Actionable curriculum recommendations directly addressing identified gaps"
    )


def _get_standard_display_id(comp: StandardComparison) -> str:
    """Return human-readable identifier for a standard, avoiding internal record IDs."""
    if comp.standard_id:
        return comp.standard_id
    if comp.title:
        return comp.title
    if comp.explanation:
        snippet = comp.explanation[:30].strip().replace("\n", " ")
        if snippet:
            return f"Unnumbered ({snippet}...)"
    if comp.concept:
        return comp.concept
    return comp.record_id


def _deterministic_prioritization(gaps: List[StandardComparison]) -> List[PrioritizedGap]:
    """Deterministic fallback prioritization if LLM synthesis is unavailable or fails."""
    prioritized = []
    for comp in gaps:
        # Use official standard_id whenever available; fallback to title, explanation snippet, concept, or record_id
        sid = _get_standard_display_id(comp)
        status = comp.status
        concept = comp.concept or "General"
        missing = comp.missing_aspects or [comp.explanation]

        if status == CoverageStatus.NO_EVIDENCE_FOUND.value:
            priority = "High"
            rationale = f"Complete omission from course materials. Foundational {concept.lower()} instruction must be developed."
        elif status == CoverageStatus.GAP.value:
            if any(k in concept.lower() for k in ["algorithm", "security", "system", "hardware"]):
                priority = "High"
                rationale = f"Core foundational competency in {concept} is absent or insufficient to satisfy standards."
            else:
                priority = "Medium"
                rationale = f"Course content is introductory or tangential and fails to teach required {concept} competency."
        else:  # Partially Covered
            priority = "Medium"
            rationale = f"Core concept is partially demonstrated in course activities but requires expansion to meet complete {concept} requirements."

        prioritized.append(PrioritizedGap(
            standard_id=sid,
            priority=priority,
            missing_aspects=missing,
            pedagogical_rationale=rationale
        ))
    return prioritized


def _deterministic_recommendations(
    prioritized_gaps: List[PrioritizedGap],
    gaps: List[StandardComparison]
) -> List[CurriculumRecommendation]:
    """Deterministic fallback recommendations grouped by concept strand and missing competencies."""
    if not prioritized_gaps:
        return [
            CurriculumRecommendation(
                recommendation_id="REC-01",
                title="Curriculum Maintenance and Periodic Review",
                target_standards=[],
                action_plan="All evaluated standards are satisfactorily covered. Maintain existing course modules.",
                suggested_topics=[],
                estimated_effort="Low"
            )
        ]

    # Map official standard ID, title, unnumbered identifier, or record ID to comparison record
    comp_by_id: Dict[str, StandardComparison] = {}
    for c in gaps:
        if c.standard_id:
            comp_by_id[c.standard_id] = c
        if c.title:
            comp_by_id[c.title] = c
        if c.record_id:
            comp_by_id[c.record_id] = c
        disp_id = _get_standard_display_id(c)
        if disp_id:
            comp_by_id[disp_id] = c
        if c.concept:
            comp_by_id.setdefault(c.concept, c)

    # Group standard IDs by concept strand
    gaps_by_concept: Dict[str, List[str]] = {}
    for pgap in prioritized_gaps:
        # Ensure internal record_ids are never used as target standard identifiers
        target_id = pgap.standard_id
        if target_id.startswith("rec_"):
            comp = comp_by_id.get(target_id)
            if comp:
                target_id = _get_standard_display_id(comp)

        comp = comp_by_id.get(pgap.standard_id) or comp_by_id.get(target_id)
        concept = (comp.concept if comp and comp.concept else "General Curriculum").strip()
        gaps_by_concept.setdefault(concept, []).append(target_id)

    recommendations: List[CurriculumRecommendation] = []
    rec_idx = 1

    # Well-defined, modular instructional templates per strand
    strand_templates = {
        "Systems & Security": {
            "title": "Develop Computing Systems Architecture and Cybersecurity Modules",
            "action_plan": "Create dedicated instructional units addressing hardware/software interaction (input, processing, storage, output), information security principles (CIA triad), and wired vs. wireless network infrastructure.",
            "default_topics": ["Hardware-Software Interaction", "CIA Triad (Confidentiality, Integrity, Availability)", "Network Components & Transmission Media"],
            "effort": "High"
        },
        "Computing & Society": {
            "title": "Integrate Historical Computing Impacts, Ethics, and Emerging Technology Evaluation",
            "action_plan": "Augment digital citizenship lessons with case studies on diverse computing pioneers, structured decision frameworks for evaluating emerging technologies, and scenarios analyzing appropriate vs. inappropriate uses of computing.",
            "default_topics": ["Diverse Contributions in Computing History", "Evaluating Emerging Technologies", "Ethical & Contextual Limits of Computing", "Professional Teamwork in Tech"],
            "effort": "Medium"
        },
        "Data & Analysis": {
            "title": "Expand Data Science Investigations, Variability Analysis, and Data Privacy",
            "action_plan": "Extend current simulation activities into full data investigations: introduce computational tools (spreadsheets/sensors) for collecting quantitative and qualitative data, identifying data variability and outliers, and examining privacy risks of data-driven systems.",
            "default_topics": ["Data Collection Tools & Organization", "Data Variability & Outlier Analysis", "Benefits and Privacy Risks of Data Systems"],
            "effort": "Medium"
        },
        "Algorithms & Design": {
            "title": "Strengthen Algorithmic Representation, Human-Centered Design, and Machine Learning",
            "action_plan": "Add visual algorithm planning activities (flowcharts, state diagrams, index card sequences) prior to coding, and expand design lessons to articulate human-centered design principles (accessibility, fairness, user needs).",
            "default_topics": ["Visual Representation of Algorithms", "Human-Centered Design Principles", "Training Data Bias & Model Evaluation"],
            "effort": "Medium"
        },
        "Programming": {
            "title": "Enhance Modular Collaboration, Code Documentation, and Systematic Debugging",
            "action_plan": "Incorporate structured practices for multi-student component integration, expand variable comparison logic in conditional statements, institutionalize in-code documentation and project planning sheets, and teach systematic debugging routines.",
            "default_topics": ["Collaborative Component Assembly", "Variable Comparison Logic", "Code Documentation & Planning Guides", "Systematic Debugging Strategies"],
            "effort": "Medium"
        },
    }

    for concept, sids in gaps_by_concept.items():
        template = None
        for key, tmpl in strand_templates.items():
            if key.lower() in concept.lower() or concept.lower() in key.lower():
                template = tmpl
                break

        if template:
            recommendations.append(CurriculumRecommendation(
                recommendation_id=f"REC-{rec_idx:02d}",
                title=template["title"],
                target_standards=sids,
                action_plan=template["action_plan"],
                suggested_topics=list(template["default_topics"]),
                estimated_effort=template["effort"]
            ))
        else:
            # Dynamic fallback for unmapped concepts
            derived_topics = []
            for sid in sids:
                comp = comp_by_id.get(sid)
                if comp and comp.missing_aspects:
                    for ma in comp.missing_aspects[:2]:
                        clean_topic = ma.split("(")[0].strip()
                        if len(clean_topic) < 45 and clean_topic not in derived_topics:
                            derived_topics.append(clean_topic)
            if not derived_topics:
                derived_topics = [f"{concept} Core Concepts", f"{concept} Applied Projects"]

            recommendations.append(CurriculumRecommendation(
                recommendation_id=f"REC-{rec_idx:02d}",
                title=f"Enhance Instructional Coverage in {concept}",
                target_standards=sids,
                action_plan=f"Develop targeted instructional content, hands-on practice, and assessments addressing identified gaps in {concept}.",
                suggested_topics=derived_topics[:4],
                estimated_effort="Medium"
            ))
        rec_idx += 1

    return recommendations


def generate_gap_report(
    course_id: str,
    comparisons: List[StandardComparison],
    llm: Optional[Any] = None
) -> GapAnalysisReport:
    """Generate a comprehensive GapAnalysisReport from per-standard comparison results."""
    # Exclude parent grouping headings (e.g. 5.GR.C.5) whenever their subparts (e.g. 5.GR.C.5(a)) are present
    subpart_parents = {
        c.standard_id.split("(")[0]
        for c in comparisons
        if c.standard_id and "(" in c.standard_id and c.standard_id.endswith(")")
    }
    if subpart_parents:
        comparisons = [
            c for c in comparisons
            if not (c.standard_id and c.standard_id in subpart_parents)
        ]

    total_standards = len(comparisons)
    if total_standards == 0:
        return GapAnalysisReport(
            course_id=course_id,
            total_standards=0,
            evaluated_count=0,
            failed_count=0,
            covered_count=0,
            partially_covered_count=0,
            gap_count=0,
            no_evidence_count=0,
            coverage_percentage=0.0,
            is_incomplete=False,
            coverage_matrix=[],
            prioritized_gaps=[],
            recommendations=[],
            model_used=config.get_active_model_name(),
            generated_at=datetime.now(timezone.utc).isoformat()
        )

    # 1. Aggregate Coverage Statistics distinguishing completed vs failed evaluations
    evaluated_count = sum(
        1 for c in comparisons
        if getattr(c, "evaluation_status", EvaluationStatus.COMPLETED.value) == EvaluationStatus.COMPLETED.value
    )
    failed_count = sum(
        1 for c in comparisons
        if getattr(c, "evaluation_status", EvaluationStatus.COMPLETED.value) == EvaluationStatus.FAILED.value
    )
    is_incomplete = failed_count > 0

    covered_count = sum(
        1 for c in comparisons
        if getattr(c, "evaluation_status", EvaluationStatus.COMPLETED.value) == EvaluationStatus.COMPLETED.value
        and c.status == CoverageStatus.COVERED.value
    )
    partially_covered_count = sum(
        1 for c in comparisons
        if getattr(c, "evaluation_status", EvaluationStatus.COMPLETED.value) == EvaluationStatus.COMPLETED.value
        and c.status == CoverageStatus.PARTIALLY_COVERED.value
    )
    gap_count = sum(
        1 for c in comparisons
        if getattr(c, "evaluation_status", EvaluationStatus.COMPLETED.value) == EvaluationStatus.COMPLETED.value
        and c.status == CoverageStatus.GAP.value
    )
    no_evidence_count = sum(
        1 for c in comparisons
        if getattr(c, "evaluation_status", EvaluationStatus.COMPLETED.value) == EvaluationStatus.COMPLETED.value
        and c.status == CoverageStatus.NO_EVIDENCE_FOUND.value
    )

    # Coverage percentage is strictly based on successfully evaluated standards
    coverage_percentage = round((covered_count / evaluated_count) * 100.0, 2) if evaluated_count > 0 else 0.0

    # 2. Identify Non-Covered Standards (Gaps) - Strictly exclude failed evaluations
    gap_comparisons = [
        c for c in comparisons
        if getattr(c, "evaluation_status", EvaluationStatus.COMPLETED.value) == EvaluationStatus.COMPLETED.value
        and c.status in (
            CoverageStatus.PARTIALLY_COVERED.value,
            CoverageStatus.GAP.value,
            CoverageStatus.NO_EVIDENCE_FOUND.value
        )
    ]

    valid_gap_ids = set()
    for c in gap_comparisons:
        if c.standard_id:
            valid_gap_ids.add(c.standard_id)
        if c.title:
            valid_gap_ids.add(c.title)
        if c.concept:
            valid_gap_ids.add(c.concept)
        if c.record_id:
            valid_gap_ids.add(c.record_id)
        disp_id = _get_standard_display_id(c)
        if disp_id:
            valid_gap_ids.add(disp_id)

    prioritized_gaps: List[PrioritizedGap] = []
    recommendations: List[CurriculumRecommendation] = []

    # If no gaps exist, construct maintenance recommendation immediately
    if not gap_comparisons:
        prioritized_gaps = []
        recommendations = _deterministic_recommendations([], gap_comparisons)
    else:
        # 3. LLM Synthesis for Gap Prioritization and Recommendations
        model = llm or get_shared_llm(max_tokens=REPORT_GENERATOR_MAX_TOKENS)

        # Group non-covered standards by concept strand for compact, structured input
        gaps_by_concept: Dict[str, List[StandardComparison]] = {}
        for c in gap_comparisons:
            concept_name = c.concept or "General"
            gaps_by_concept.setdefault(concept_name, []).append(c)

        gap_summaries = []
        for concept_name, comps in gaps_by_concept.items():
            gap_summaries.append(f"### Strand: {concept_name}")
            for c in comps:
                sid = c.standard_id or c.record_id
                missing_str = "; ".join(c.missing_aspects[:3]) if c.missing_aspects else "Core competencies incomplete"
                gap_summaries.append(f"- Standard [{sid}] ({c.status}): Unmet requirements: {missing_str}")
        gaps_text = "\n".join(gap_summaries)

        user_prompt = f"""COURSE ID: {course_id}
TOTAL STANDARDS IN SCOPE: {total_standards}
SUCCESSFULLY EVALUATED: {evaluated_count}
FAILED/INCOMPLETE: {failed_count}
COVERED: {covered_count}
PARTIALLY COVERED: {partially_covered_count}
GAPS (INSUFFICIENT EVIDENCE): {gap_count}
NO EVIDENCE FOUND: {no_evidence_count}

IDENTIFIED CURRICULUM DEFICIENCIES (GROUPED BY STRAND):
{gaps_text}

SYNTHESIS TASK:
1. Provide prioritized gaps with distinct, pedagogical rationales (High, Medium, or Low priority).
2. Group related standards into cohesive, modular recommendations by curricular unit/strand (typically 3 to 6 recommendations).
3. Ensure EVERY non-covered standard ID is included in at least one recommendation's target_standards list.
4. CRITICAL: target_standards must strictly contain official standard IDs from the identified deficiencies above. NEVER use internal record IDs (e.g. 'rec_...') or invent identifiers.
5. Give concrete, practical titles (avoiding generic "Develop Core Modules"), actionable teacher steps, specific suggested topics, and reasonable effort estimates.
"""

        messages = [
            SystemMessage(content=REPORT_GENERATOR_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt)
        ]

        try:
            if hasattr(model, "invoke_structured"):
                synthesis: ReportSynthesisSchema = model.invoke_structured(
                    messages=messages,
                    schema=ReportSynthesisSchema
                )
                prioritized_gaps = synthesis.prioritized_gaps
                recommendations = synthesis.recommendations

            # Ensure valid non-empty outputs; fallback if model returned empty
            if not prioritized_gaps:
                logger.info("Report Generator: Model returned empty prioritized_gaps. Applying fallback.")
                prioritized_gaps = _deterministic_prioritization(gap_comparisons)
            if not recommendations:
                logger.info("Report Generator: Model returned empty recommendations. Applying fallback.")
                recommendations = _deterministic_recommendations(prioritized_gaps, gap_comparisons)

        except Exception as e:
            logger.warning(
                f"Report Generator: LLM synthesis failed ({e}). Applying strand-based deterministic fallback."
            )
            prioritized_gaps = _deterministic_prioritization(gap_comparisons)
            recommendations = _deterministic_recommendations(prioritized_gaps, gap_comparisons)

        # Sanitize recommendation targets: strictly valid non-covered standard IDs, no rec_... IDs
        cleaned_recs: List[CurriculumRecommendation] = []
        for rec in recommendations:
            cleaned_targets = []
            for tid in rec.target_standards:
                clean_tid = tid.strip()
                if clean_tid.startswith("rec_"):
                    continue
                if clean_tid in valid_gap_ids and clean_tid not in cleaned_targets:
                    cleaned_targets.append(clean_tid)
            if cleaned_targets:
                rec.target_standards = cleaned_targets
                cleaned_recs.append(rec)

        # Guarantee coverage for any unassigned gap standards
        assigned_ids = {tid for r in cleaned_recs for tid in r.target_standards}
        unassigned_gap_comps = [
            c for c in gap_comparisons
            if not ({c.standard_id, c.title, c.concept, c.record_id, _get_standard_display_id(c)} & assigned_ids)
        ]
        if unassigned_gap_comps:
            fallback_recs = _deterministic_recommendations([], unassigned_gap_comps)
            start_idx = len(cleaned_recs) + 1
            for fr in fallback_recs:
                fr.recommendation_id = f"REC-{start_idx:02d}"
                start_idx += 1
                cleaned_recs.append(fr)

        recommendations = cleaned_recs if cleaned_recs else _deterministic_recommendations(prioritized_gaps, gap_comparisons)

        # Sanitize prioritized gaps: exclude rec_... IDs and invalid IDs
        cleaned_gaps: List[PrioritizedGap] = []
        seen_gap_sids = set()
        for pg in prioritized_gaps:
            sid = pg.standard_id.strip()
            if sid.startswith("rec_") or sid not in valid_gap_ids or sid in seen_gap_sids:
                continue
            seen_gap_sids.add(sid)
            cleaned_gaps.append(pg)

        # Ensure all gap standards have prioritized gap entries
        unassigned_sids = [
            c for c in gap_comparisons
            if not ({c.standard_id, c.title, c.concept, c.record_id, _get_standard_display_id(c)} & seen_gap_sids)
        ]
        if unassigned_sids:
            fallback_gaps = _deterministic_prioritization(unassigned_sids)
            cleaned_gaps.extend(fallback_gaps)

        prioritized_gaps = cleaned_gaps

    # 4. Assemble Final GapAnalysisReport
    report = GapAnalysisReport(
        course_id=course_id,
        total_standards=total_standards,
        evaluated_count=evaluated_count,
        failed_count=failed_count,
        covered_count=covered_count,
        partially_covered_count=partially_covered_count,
        gap_count=gap_count,
        no_evidence_count=no_evidence_count,
        coverage_percentage=coverage_percentage,
        is_incomplete=is_incomplete,
        coverage_matrix=comparisons,
        prioritized_gaps=prioritized_gaps,
        recommendations=recommendations,
        model_used=config.get_active_model_name(),
        generated_at=datetime.now(timezone.utc).isoformat()
    )

    return report


def report_generator_node(state: AgentState) -> Dict[str, Any]:
    """LangGraph node function for Agent 3: Report Generator."""
    course_id = state.get("course_id", "course_unknown")
    raw_comparisons = state.get("comparison_results", [])

    if not raw_comparisons:
        return {
            "workflow_status": "FAILED",
            "errors": state.get("errors", []) + ["Report Generator: No comparison results found in state."]
        }

    try:
        # Convert dictionary comparison items back to StandardComparison models
        comparisons = [StandardComparison.model_validate(c) for c in raw_comparisons]
        report = generate_gap_report(course_id=course_id, comparisons=comparisons)

        return {
            "final_report": report.model_dump(),
            "workflow_status": "COMPLETED"
        }
    except Exception as e:
        logger.error(f"Report Generator node error: {e}", exc_info=True)
        return {
            "workflow_status": "FAILED",
            "errors": state.get("errors", []) + [f"Report Generator failure: {str(e)}"]
        }

