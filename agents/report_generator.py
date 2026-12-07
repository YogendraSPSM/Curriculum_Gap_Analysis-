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
   - High Priority: Core foundational omissions, prerequisite competencies, or essential framework expectations with major gaps.
   - Medium Priority: Applied competencies requiring targeted instructional depth, structured practice, or expanded coverage.
   - Low Priority: Specialized enrichments or minor boundary constraints.
   - Provide a distinct, actionable pedagogical_rationale for each standard explaining why it matters for student learning progression.
2. Actionable curriculum recommendations directly targeting the identified gaps.
   - Group related standards into modular instructional recommendations by concept strand or curricular unit (typically 3 to 6 cohesive recommendations).
   - Every recommendation MUST target specific standard IDs from the identified gaps, and ALL non-covered standards must be accounted for across the recommendations.
   - Avoid generic recommendation titles such as "Develop Core Instructional Modules" without explaining what those modules should teach.
   - Title must be concrete and descriptive of the target standard domain, missing competencies, and instructional focus derived from the evaluated standards.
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
            if len(missing) >= 2:
                priority = "High"
                rationale = f"Core foundational competency in {concept} is absent or insufficient across multiple required expectations."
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

    pgap_by_id: Dict[str, PrioritizedGap] = {
        pg.standard_id: pg for pg in prioritized_gaps if pg.standard_id
    }

    for concept, sids in gaps_by_concept.items():
        group_comps: List[StandardComparison] = []
        seen_comp_ids = set()
        for sid in sids:
            comp = comp_by_id.get(sid)
            if comp and comp.record_id not in seen_comp_ids:
                seen_comp_ids.add(comp.record_id)
                group_comps.append(comp)

        derived_topics: List[str] = []
        supported_context: List[str] = []
        missing_summaries: List[str] = []
        titles_context: List[str] = []

        for sid in sids:
            comp = comp_by_id.get(sid)
            pgap = pgap_by_id.get(sid)
            raw_missing: List[str] = []
            if comp and comp.missing_aspects:
                raw_missing.extend(comp.missing_aspects)
            elif pgap and pgap.missing_aspects:
                raw_missing.extend(pgap.missing_aspects)
            elif comp and comp.explanation:
                raw_missing.append(comp.explanation.split(".")[0].strip())

            for ma in raw_missing:
                clean_topic = ma.split("(")[0].strip().rstrip(".,;:")
                if clean_topic and clean_topic not in missing_summaries:
                    missing_summaries.append(clean_topic)
                if clean_topic and len(clean_topic) <= 80 and clean_topic not in derived_topics:
                    derived_topics.append(clean_topic)

            if comp:
                if comp.title and comp.title.strip() not in titles_context:
                    titles_context.append(comp.title.strip())
                for sa in (comp.supported_aspects or [])[:2]:
                    clean_sa = sa.strip().rstrip(".,;:")
                    if clean_sa and clean_sa not in supported_context:
                        supported_context.append(clean_sa)

        if not derived_topics:
            if titles_context:
                derived_topics = titles_context[:4]
            else:
                derived_topics = [f"{concept} Core Expectations", f"{concept} Guided Practice"]

        # Derive descriptive title from actual concept, standard titles, or missing topics
        if concept and concept != "General Curriculum":
            if titles_context and len(titles_context) == 1:
                rec_title = f"Strengthen {concept}: {titles_context[0]}"
            else:
                rec_title = f"Strengthen Instructional Coverage in {concept}"
        elif titles_context:
            rec_title = f"Address Curriculum Gaps in {titles_context[0]}"
        elif derived_topics:
            rec_title = f"Develop Instruction for {derived_topics[0]}"
        else:
            rec_title = "Address Identified Standard Coverage Gaps"

        # Derive action plan from actual gap statuses, missing aspects, and existing course context
        has_no_evidence = any(c.status == CoverageStatus.NO_EVIDENCE_FOUND.value for c in group_comps)
        has_gap = any(c.status == CoverageStatus.GAP.value for c in group_comps)
        focus_items = "; ".join(missing_summaries[:3]) if missing_summaries else concept

        plan_parts: List[str] = []
        if has_no_evidence:
            plan_parts.append(
                f"Design and integrate new instructional lessons, guided practice, and assessments in {concept} "
                f"to address missing expectations ({focus_items})."
            )
        elif has_gap:
            plan_parts.append(
                f"Replace superficial or introductory mentions in {concept} with explicit instruction and "
                f"student practice covering: {focus_items}."
            )
        else:
            plan_parts.append(
                f"Expand existing {concept} coursework with targeted activities and formative checks "
                f"covering unmet requirements: {focus_items}."
            )

        if supported_context:
            plan_parts.append(
                f"Build directly upon existing course coverage of {', '.join(supported_context[:2])}."
            )

        # Subject-agnostic effort estimation based on omission severity and scope
        if has_no_evidence or len(sids) >= 3:
            effort = "High"
        elif has_gap or len(missing_summaries) >= 2:
            effort = "Medium"
        else:
            effort = "Low"

        recommendations.append(CurriculumRecommendation(
            recommendation_id=f"REC-{rec_idx:02d}",
            title=rec_title,
            target_standards=sids,
            action_plan=" ".join(plan_parts),
            suggested_topics=derived_topics[:5],
            estimated_effort=effort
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

