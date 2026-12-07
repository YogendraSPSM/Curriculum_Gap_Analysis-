"""Standards parser module converting unstructured standards into validated Pydantic records.

Supports diverse standards frameworks with or without official standard IDs.
Does not invent artificial standard IDs; uses an internal record_id for tracking.
Operates 100% deterministically without external LLM calls.
"""

from __future__ import annotations
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple, Union
from pydantic import BaseModel, Field

import config
from rag.document_utils import extract_document_content, ExtractedDocument, compute_sha256


class StandardRecord(BaseModel):
    """Pydantic model representing a structured educational or skills standard."""
    record_id: str = Field(description="Deterministic internal record identifier")
    standard_id: Optional[str] = Field(default=None, description="Official framework ID if present; None otherwise")
    title: Optional[str] = Field(default=None, description="Title or concise name of the standard")
    description: str = Field(description="Core description or performance expectation")
    grade_or_level: Optional[str] = Field(default=None, description="Target grade band or proficiency level")
    concept: Optional[str] = Field(default=None, description="Broad domain/strand/concept")
    subconcept: Optional[str] = Field(default=None, description="Subconcept or specific subcategory")
    boundary_statement: Optional[str] = Field(default=None, description="Boundary statement, assessment limit, or clarification")
    practices: List[str] = Field(default_factory=list, description="Associated educational practices or skills")
    learning_objectives: List[str] = Field(default_factory=list, description="Specific measurable learning objectives")
    source_document: str = Field(description="Filename or source document reference")
    source_page: Optional[int] = Field(default=None, description="1-indexed source page number")
    raw_text: str = Field(description="Raw unmodified standard block text")


class StandardsParseResult(BaseModel):
    """Container holding successfully parsed records and unparsed diagnostic logs."""
    source_document: str
    total_parsed: int
    standards: List[StandardRecord]
    unparsed_blocks: List[dict] = Field(default_factory=list)
    source_hash: Optional[str] = Field(default=None, description="SHA-256 hash of the source document")
    page_count: Optional[int] = Field(default=None, description="Total number of pages in source document")
    standards_with_id: Optional[int] = Field(default=None, description="Count of standards with official IDs")
    standards_without_id: Optional[int] = Field(default=None, description="Count of standards without official IDs")


# Generalized Regex Patterns for Standard IDs
STANDARD_ID_PATTERNS = [
    # CSTA style: E5-ALG-PS-01, 1A-CS-01, 1B-AP-10, 2-NI-05, 3B-AP-22, MS-SOC-CE-44, HS-SOC-CE-45
    re.compile(r"\b(?P<id>(?:E[K0-9]|MS|HS|[0-3][A-B]?)-[A-Z]{2,4}(?:-[A-Z]{2,4})?-\d{2})\b", re.IGNORECASE),
    # Common Core ELA and Math style: CCSS.ELA-LITERACY.RI.5.1, RI.5.1, RL.5.4, W.5.1, SL.5.1, L.5.4, 5.NBT.A.1
    re.compile(r"\b(?P<id>(?:CCSS\.(?:ELA-LITERACY\.)?)?(?:RI|RL|RF|RH|RST|W|WHST|SL|L)\.[K0-9]+(?:\.[0-9]+)?(?:\([a-z]\))?)\b"),
    # Maryland MCCRS / State math style with optional subpart: 5.GR.C.4, 5.GR.C.5(a), 5.NOS.B.4(b)
    re.compile(r"\b(?P<id>[0-9K]+\.[A-Z]{2,4}\.[A-Z]\.[0-9]+(?:\([a-z]\))?)\b"),
    # State CS style: K-2.CS.D.01, 3-5.AP.M.02, 6-8.IC.01, 9-12.DA.03 (requires number after strand)
    re.compile(r"\b(?P<id>(?:K-2|[0-9]+(?:-[0-9]+)?)\.[A-Z]{2,4}\.[A-Z0-9]+\.[0-9]+(?:\([a-z]\))?)\b"),
    # Generic standard code: e.g. CS.5.1, STD-102, COMP.4.A (case-sensitive to exclude filenames and lowercase words)
    re.compile(r"\b(?P<id>[A-Z]{2,6}(?:[-_\.][A-Z0-9]+){1,4})\b"),
]


def _generate_record_id(source_doc: str, page: Optional[int], text: str) -> str:
    """Generate a deterministic 12-char internal record ID."""
    prefix = f"{source_doc}_{page or 1}_{text.strip()[:100]}"
    digest = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
    return f"rec_{digest[:12]}"


def _extract_standard_id(block: str) -> Optional[str]:
    """Search for an official standard identifier pattern in a text block."""
    for pattern in STANDARD_ID_PATTERNS:
        match = pattern.search(block)
        if match:
            candidate = match.group("id")
            cand_lower = candidate.lower()
            # Discard filenames, extensions, and common hyphenated words
            if any(cand_lower.endswith(ext) for ext in [".pdf", ".txt", ".doc", ".docx", ".png", ".jpg", ".html"]):
                continue
            if cand_lower in {"one-on-one", "step-by-step", "e-learning", "hands-on"}:
                continue
            return candidate
    return None


def _parse_labeled_block(block: str) -> dict:
    """Extract standard attributes using common structural labels (Title, Concept, Clarification, etc.)."""
    attributes: dict = {
        "title": None,
        "description": None,
        "concept": None,
        "subconcept": None,
        "boundary_statement": None,
        "grade_or_level": None,
        "practices": [],
        "learning_objectives": []
    }

    # Extract Title
    title_match = re.search(r"^(?:Title):\s*([^\n\r]+)", block, re.IGNORECASE | re.MULTILINE)
    if title_match:
        attributes["title"] = title_match.group(1).strip()

    # Extract Description
    desc_match = re.search(
        r"^(?:Description):\s*([^\n\r]+(?:\n(?![A-Z][a-zA-Z\s]+:)[^\n\r]+)*)",
        block,
        re.IGNORECASE | re.MULTILINE
    )
    if desc_match:
        attributes["description"] = desc_match.group(1).strip()

    # Extract Boundary / Clarification Statement
    boundary_match = re.search(
        r"(?:Clarification(?:\s+Statement)?|Boundary(?:\s+Statement)?|Assessment\s+Boundary):\s*([^\n\r]+(?:\n(?![A-Z][a-zA-Z\s]+:)[^\n\r]+)*)",
        block,
        re.IGNORECASE
    )
    if boundary_match:
        attributes["boundary_statement"] = boundary_match.group(1).strip()

    # Extract Concept / Strand
    concept_match = re.search(r"(?:Concept|Strand|Domain):\s*([^\n\r]+)", block, re.IGNORECASE)
    if concept_match:
        attributes["concept"] = concept_match.group(1).strip()

    # Extract Subconcept
    subconcept_match = re.search(r"(?:Subconcept|Topic):\s*([^\n\r]+)", block, re.IGNORECASE)
    if subconcept_match:
        attributes["subconcept"] = subconcept_match.group(1).strip()

    # Extract Grade or Level
    grade_match = re.search(r"(?:Grade(?:\s+Level)?|Level):\s*([^\n\r]+)", block, re.IGNORECASE)
    if grade_match:
        attributes["grade_or_level"] = grade_match.group(1).strip()

    return attributes


def parse_maryland_mccrs_standards(doc: ExtractedDocument) -> Optional[List[StandardRecord]]:
    """Parse educational standards formatted according to Maryland MCCRS Companion Guides.

    Extracts genuine standard declarations and subparts (e.g. 5.GR.C.4, 5.GR.C.5(a)),
    preserves parent/child grouping context, excludes cluster headings (e.g. 5.GR.C),
    prerequisite references (e.g. 4.GR.A.3), historical notes ('Previously 5.MD.C.3'),
    and explanatory narrative paragraphs.
    """
    sample_text = "".join([p.text for p in doc.pages[:min(5, len(doc.pages))]])
    is_mccrs = "MCCRS" in sample_text or "Maryland State Department of Education" in sample_text
    if not is_mccrs:
        # Check if Maryland standard ID pattern appears at line starts
        has_md_pattern = any(
            re.search(r"^[0-9K]+\.[A-Z]{2,4}\.[A-Z]\.[0-9]+(?:[:\s]|\s*\n)", p.text, re.MULTILINE)
            for p in doc.pages
        )
        if not has_md_pattern:
            return None

    std_header_re = re.compile(
        r"^(?P<id>[0-9K]+\.[A-Z]{2,4}\.[A-Z]\.[0-9]+)(?![a-zA-Z0-9])\s*[:\n\r]?\s*(?P<desc>[^\n\r]+(?:\n(?!(?:[a-z][\.\)]|Content Progression|Examples and Clarifications|Students should have the opportunity to|Where are students|Previously|\b[0-9K]+\.[A-Z]{2,4}\.[A-Z]\.[0-9]+))[^\n\r]+)*)",
        re.MULTILINE
    )
    cluster_re = re.compile(
        r"(?:Cluster:\s*)?(?P<cluster>[0-9K]+\.[A-Z]{2,4}\.[A-Z])(?:\s*[:\n\r]|\s+)(?P<cluster_title>[A-Za-z\s,;:'\"-\.]+)",
        re.MULTILINE
    )
    subpart_re = re.compile(
        r"(?:^|\n)\s*(?P<subpart>[a-z])[\.\)]\s*(?P<desc>[^\n\r]+(?:\n(?!(?:[a-z][\.\)]|Content Progression|Examples and Clarifications|Students should have the opportunity to|Where are students|Previously|\b[0-9K]+\.[A-Z]{2,4}\.[A-Z]\.[0-9]+))[^\n\r]+)*)"
    )

    records: List[StandardRecord] = []
    seen_ids = set()
    current_cluster = "Mathematics"

    for page in doc.pages:
        page_text = page.text

        # 1. Track cluster headings for conceptual context without creating standalone standards
        cm = cluster_re.search(page_text)
        if cm:
            cid = cm.group("cluster").strip()
            ctitle = " ".join(cm.group("cluster_title").split()).strip().rstrip(".")
            current_cluster = f"{cid}: {ctitle}"

        # 2. Extract pedagogical guidance / clarifications
        clarification: Optional[str] = None
        if "Examples and Clarifications" in page_text:
            ex_text = page_text.split("Examples and Clarifications", 1)[1]
            for end_marker in ["Students should have the opportunity to", "Previously", "Where are students"]:
                if end_marker in ex_text:
                    ex_text = ex_text.split(end_marker, 1)[0]
            clean_ex = " ".join(ex_text.split()).strip()
            if clean_ex:
                clarification = clean_ex[:600]

        # 3. Scan for official standard declarations on this page
        for sm in std_header_re.finditer(page_text):
            sid = sm.group("id").strip()
            s_desc = " ".join(sm.group("desc").split()).strip()

            after_std = page_text[sm.end():]
            end_pos = len(after_std)
            for marker in [
                "Content Progression",
                "Examples and Clarifications",
                "Students should have the opportunity to",
                "Where are students coming from?",
                "Where are students going?",
                "Previously"
            ]:
                idx = after_std.find(marker)
                if idx != -1 and idx < end_pos:
                    end_pos = idx
            subparts_region = after_std[:end_pos]
            subparts = list(subpart_re.finditer(subparts_region))

            grade_val = f"Grade {sid.split('.')[0]}" if "." in sid else "Grade 5"

            if subparts:
                # Standard has child subparts: mark parent ID as seen so parent heading is never added as an independent standard
                seen_ids.add(sid)
                for sp in subparts:
                    sub_letter = sp.group("subpart").strip()
                    sub_desc = " ".join(sp.group("desc").split()).strip()
                    full_sid = f"{sid}({sub_letter})"
                    if full_sid in seen_ids:
                        continue
                    seen_ids.add(full_sid)

                    rid = _generate_record_id(doc.filename, page.page_number, sub_desc)
                    records.append(StandardRecord(
                        record_id=rid,
                        standard_id=full_sid,
                        title=None,
                        description=sub_desc,
                        grade_or_level=grade_val,
                        concept=current_cluster,
                        subconcept=f"{sid}: {s_desc}",
                        boundary_statement=clarification,
                        practices=[],
                        learning_objectives=[],
                        source_document=doc.filename,
                        source_page=page.page_number,
                        raw_text=f"{full_sid}: {sub_desc}"
                    ))
            else:
                # Standard has no subparts: evaluate the single standard
                if sid in seen_ids:
                    continue
                seen_ids.add(sid)

                rid = _generate_record_id(doc.filename, page.page_number, s_desc)
                records.append(StandardRecord(
                    record_id=rid,
                    standard_id=sid,
                    title=None,
                    description=s_desc,
                    grade_or_level=grade_val,
                    concept=current_cluster,
                    subconcept=None,
                    boundary_statement=clarification,
                    practices=[],
                    learning_objectives=[],
                    source_document=doc.filename,
                    source_page=page.page_number,
                    raw_text=f"{sid}: {s_desc}"
                ))

    # Treat parent/grouping headings (e.g. 5.GR.C.5) as parent groupings rather than
    # independent evaluable standards whenever their subparts (e.g. 5.GR.C.5(a)) are present.
    subpart_parents = {
        r.standard_id.split("(")[0]
        for r in records
        if r.standard_id and "(" in r.standard_id and r.standard_id.endswith(")")
    }
    if subpart_parents:
        records = [
            r for r in records
            if not (r.standard_id and r.standard_id in subpart_parents)
        ]

    return records if records else None


def parse_common_core_standards(doc: ExtractedDocument) -> Optional[List[StandardRecord]]:
    """Parse educational standards formatted according to Common Core State Standards (CCSS).

    Supports English Language Arts & Literacy (RI, RL, RF, RH, RST, W, WHST, SL, L)
    and Mathematics standards. Preserves complete standard descriptions and lettered subparts
    (a, b, c, d) within their respective standards. Discards document metadata, source links,
    explanatory scope notes, filenames, and phrases such as 'one-on-one'.
    """
    sample_text = "".join([p.text for p in doc.pages[:min(4, len(doc.pages))]])
    has_ccss_indicator = (
        "Common Core" in sample_text
        or "CCSS" in sample_text
        or "English Language Arts" in sample_text
        or any(
            re.search(
                r"^(?:CCSS\.(?:ELA-LITERACY\.)?)?(?:RI|RL|RF|RH|RST|W|WHST|SL|L)\.[K0-9]+",
                p.text,
                re.MULTILINE,
            )
            for p in doc.pages
        )
    )
    if not has_ccss_indicator:
        return None

    # Matches a CCSS standard declaration line at the start of a line
    std_header_re = re.compile(
        r"^(?P<id>(?:CCSS\.(?:ELA-LITERACY\.)?)?(?:RI|RL|RF|RH|RST|W|WHST|SL|L)\.[K0-9]+(?:\.[0-9]+)?(?:\([a-z]\))?)(?:\s{2,}|\t+|:\s*|\s*\|\s*|\s+)(?P<rest>[^\n\r]*)",
        re.MULTILINE,
    )

    stop_patterns = [
        re.compile(r"^\s*(?:\d+\.\s*)?(?:Reading|Writing|Speaking and Listening|Language)\s*Standards?", re.IGNORECASE),
        re.compile(r"^\s*Reading:\s*(?:Informational Text|Literature)", re.IGNORECASE),
        re.compile(r"^\s*Source note:", re.IGNORECASE),
        re.compile(r"^\s*Source and verification details", re.IGNORECASE),
        re.compile(r"^\s*Important scope note", re.IGNORECASE),
        re.compile(r"^\s*How to use this file", re.IGNORECASE),
        re.compile(r"^\s*Official source", re.IGNORECASE),
        re.compile(r"^\s*Grade \d+ Common Core ELA", re.IGNORECASE),
        re.compile(r"^\s*For a fair gap-analysis test", re.IGNORECASE),
        re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
    ]

    strand_concept_map = {
        "RI": "Reading: Informational Text",
        "RL": "Reading: Literature",
        "RF": "Reading: Foundational Skills",
        "RH": "Reading: History/Social Studies",
        "RST": "Reading: Science & Technical Subjects",
        "W": "Writing",
        "WHST": "Writing in History/Social Studies, Science, and Technical Subjects",
        "SL": "Speaking and Listening",
        "L": "Language",
    }

    records: List[StandardRecord] = []
    seen_ids = set()

    for page in doc.pages:
        page_text = page.text
        matches = list(std_header_re.finditer(page_text))
        for idx, m in enumerate(matches):
            raw_id = m.group("id").strip()
            rest = m.group("rest").strip()

            # Discard index/summary listings containing middle dots or multiple standard IDs
            if "·" in rest or re.search(r"\b(?:RI|RL|W|SL|L)\.[0-9]", rest):
                continue

            # Standardize standard ID
            clean_id = raw_id
            if clean_id.startswith("CCSS.ELA-LITERACY."):
                clean_id = clean_id.replace("CCSS.ELA-LITERACY.", "")
            elif clean_id.startswith("CCSS."):
                clean_id = clean_id.replace("CCSS.", "")

            # Determine strand prefix and default concept
            strand_match = re.search(r"\b(RI|RL|RF|RH|RST|W|WHST|SL|L)\b", clean_id)
            strand_code = strand_match.group(1) if strand_match else ""
            default_concept = strand_concept_map.get(strand_code, "English Language Arts")

            # Determine concept and boundary statement / page reference from rest
            concept = default_concept
            boundary: Optional[str] = None
            if "|" in rest:
                parts = [p.strip() for p in rest.split("|", 1)]
                if parts[0]:
                    concept = parts[0]
                if len(parts) > 1 and parts[1]:
                    boundary = parts[1]
            elif rest and not any(
                rest.startswith(w)
                for w in [
                    "Quote",
                    "Determine",
                    "Write",
                    "Engage",
                    "Include",
                    "Compare",
                    "Explain",
                    "Draw",
                    "Integrate",
                    "Conduct",
                ]
            ):
                concept = rest

            # Extract description block up to next standard header or page end
            start_pos = m.end()
            end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(page_text)
            desc_region = page_text[start_pos:end_pos].strip()

            # Split into lines and terminate on stop patterns
            lines = [line.strip() for line in desc_region.splitlines() if line.strip()]
            valid_lines: List[str] = []
            for line in lines:
                if any(p.search(line) for p in stop_patterns):
                    break
                valid_lines.append(line)

            # Group lines: main description vs subparts
            main_words: List[str] = []
            subparts: List[str] = []
            curr_subpart: List[str] = []
            for line in valid_lines:
                if re.match(r"^[a-z]\.\s+", line):
                    if curr_subpart:
                        subparts.append(" ".join(curr_subpart))
                    curr_subpart = [line]
                elif curr_subpart:
                    curr_subpart.append(line)
                else:
                    main_words.append(line)
            if curr_subpart:
                subparts.append(" ".join(curr_subpart))

            main_desc = " ".join(main_words).strip()
            full_desc = main_desc
            if subparts:
                full_desc = f"{main_desc}\n" + "\n".join(subparts) if main_desc else "\n".join(subparts)
            full_desc = full_desc.strip()

            # Require minimum length for genuine standard description
            if len(full_desc) < 15:
                continue

            # Deduplication
            if clean_id in seen_ids:
                continue
            seen_ids.add(clean_id)

            # Determine Grade Level
            grade_match = re.search(r"\.([K0-9]+)\.", clean_id)
            grade_str = f"Grade {grade_match.group(1)}" if grade_match else "Grade 5"

            rid = _generate_record_id(doc.filename, page.page_number, full_desc)
            records.append(
                StandardRecord(
                    record_id=rid,
                    standard_id=clean_id,
                    title=None,
                    description=full_desc,
                    grade_or_level=grade_str,
                    concept=concept,
                    subconcept=None,
                    boundary_statement=boundary,
                    practices=[],
                    learning_objectives=[],
                    source_document=doc.filename,
                    source_page=page.page_number,
                    raw_text=f"{clean_id}: {full_desc}",
                )
            )

    return records if records else None


def parse_standards_file(
    source: Union[str, Path],
    filename: Optional[str] = None,
    is_pasted: bool = False,
    save_to_active_cache: bool = False
) -> StandardsParseResult:
    """Parse a standards PDF or text into structured StandardRecord instances.

    Args:
        source: File path or raw text string.
        filename: Optional display name for source.
        is_pasted: True if source is a pasted string.
        save_to_active_cache: If True, saves successfully parsed records to active_standards.json.

    Returns:
        StandardsParseResult containing validated StandardRecord objects.
    """
    doc: ExtractedDocument = extract_document_content(
        source=source,
        course_id="standards_reference",
        filename=filename,
        is_pasted=is_pasted
    )

    resolved_page_count = (
        None if all(p.page_number is None for p in doc.pages) else len(doc.pages)
    )
    records: List[StandardRecord] = []
    unparsed: List[dict] = []

    # 1. Primary standard header pattern for structured curriculum frameworks (e.g. CSTA)
    std_header_pattern = re.compile(
        r"^(?P<id>(?:E[K0-9]|MS|HS|[0-3][A-B]?)-[A-Z]{2,4}(?:-[A-Z]{2,4})?-\d{2})\s*[-:]\s*(?P<desc>[^\n\r]+(?:\n(?!(?:Level|Concept|Subconcept|Boundary Statements|Practices):)[^\n\r]+)*)",
        re.MULTILINE
    )

    primary_standards: dict[str, dict] = {}
    for page in doc.pages:
        for m in std_header_pattern.finditer(page.text):
            sid = m.group("id")
            if sid not in primary_standards:
                start_pos = m.start()
                section_text = page.text[start_pos:start_pos + 3000]
                desc = " ".join(m.group("desc").split()).strip()

                c_match = re.search(r"Concept\(s\):\s*([^\n\r]+)", section_text)
                concept = c_match.group(1).strip() if c_match else None

                sc_match = re.search(r"Subconcept:\s*([^\n\r]+)", section_text)
                subconcept = sc_match.group(1).strip() if sc_match else None

                lvl_match = re.search(r"Level:\s*([^\n\r]+)", section_text)
                level = lvl_match.group(1).strip() if lvl_match else None

                bs_match = re.search(
                    r"Boundary Statements?\s*\n(?P<bs>[^\n\r]+(?:\n(?!(?:Practices|Dispositions|Implementation Examples|Cross-Curricular|Clarifications):)[^\n\r]+)*)",
                    section_text
                )
                bs = " ".join(bs_match.group("bs").split()).strip() if bs_match else None

                primary_standards[sid] = {
                    "id": sid,
                    "desc": desc,
                    "page": page.page_number,
                    "concept": concept,
                    "subconcept": subconcept,
                    "level": level,
                    "boundary": bs,
                    "raw_text": section_text[:500]
                }

    if primary_standards:
        for sid, info in primary_standards.items():
            record_id = _generate_record_id(doc.filename, info["page"], info["desc"])
            record = StandardRecord(
                record_id=record_id,
                standard_id=info["id"],
                title=None,
                description=info["desc"],
                grade_or_level=info["level"],
                concept=info["concept"],
                subconcept=info["subconcept"],
                boundary_statement=info["boundary"],
                practices=[],
                learning_objectives=[],
                source_document=doc.filename,
                source_page=info["page"],
                raw_text=info["raw_text"]
            )
            records.append(record)

        parse_result = StandardsParseResult(
            source_document=doc.filename,
            total_parsed=len(records),
            standards=records,
            unparsed_blocks=unparsed,
            source_hash=doc.document_hash,
            page_count=resolved_page_count,
            standards_with_id=sum(1 for s in records if s.standard_id),
            standards_without_id=sum(1 for s in records if not s.standard_id)
        )
        if save_to_active_cache and parse_result.total_parsed > 0:
            save_active_standards(
                parse_result=parse_result,
                source_hash=doc.document_hash,
                is_pasted=is_pasted
            )
        return parse_result

    # 2. Common Core Standards Parser (ELA & Mathematics)
    ccss_records = parse_common_core_standards(doc)
    if ccss_records:
        parse_result = StandardsParseResult(
            source_document=doc.filename,
            total_parsed=len(ccss_records),
            standards=ccss_records,
            unparsed_blocks=unparsed,
            source_hash=doc.document_hash,
            page_count=resolved_page_count,
            standards_with_id=sum(1 for s in ccss_records if s.standard_id),
            standards_without_id=sum(1 for s in ccss_records if not s.standard_id),
        )
        if save_to_active_cache and parse_result.total_parsed > 0:
            save_active_standards(
                parse_result=parse_result,
                source_hash=doc.document_hash,
                is_pasted=is_pasted,
            )
        return parse_result

    # 3. Maryland MCCRS Standards Parser
    mccrs_records = parse_maryland_mccrs_standards(doc)
    if mccrs_records:
        parse_result = StandardsParseResult(
            source_document=doc.filename,
            total_parsed=len(mccrs_records),
            standards=mccrs_records,
            unparsed_blocks=unparsed,
            source_hash=doc.document_hash,
            page_count=resolved_page_count,
            standards_with_id=sum(1 for s in mccrs_records if s.standard_id),
            standards_without_id=sum(1 for s in mccrs_records if not s.standard_id)
        )
        if save_to_active_cache and parse_result.total_parsed > 0:
            save_active_standards(
                parse_result=parse_result,
                source_hash=doc.document_hash,
                is_pasted=is_pasted
            )
        return parse_result

    # 4. Block-by-block fallback for explicitly structured or custom competencies
    for page in doc.pages:
        raw_blocks = [b.strip() for b in page.text.split("\n\n") if b.strip()]

        for block_idx, block in enumerate(raw_blocks):
            if len(block) < 30:
                continue

            # Skip metadata blocks, explanatory notes, instructions, and alignment tables
            block_lower = block.lower()
            if any(
                marker in block_lower
                for marker in [
                    "how to use this file",
                    "important scope note",
                    "source and verification",
                    "official source",
                    "selected common core state standards",
                    "for a fair gap-analysis",
                    "standards alignment reference",
                    "open the complete official common core",
                ]
            ):
                continue

            std_id = _extract_standard_id(block)
            attrs = _parse_labeled_block(block)

            # Determine core description
            clean_desc = attrs.get("description")
            title = attrs.get("title")

            if not clean_desc:
                description_lines: List[str] = []
                for line in block.splitlines():
                    if re.match(r"^(Standard(?:\s+ID)?|Title|Description|Clarification|Boundary|Concept|Subconcept|Domain|Grade|Level):", line.strip(), re.IGNORECASE):
                        continue
                    description_lines.append(line.strip())

                clean_desc = " ".join(description_lines).strip()
                if std_id and clean_desc.startswith(std_id):
                    remainder = clean_desc[len(std_id):].lstrip(" -:.\t")
                    if remainder:
                        clean_desc = remainder

                if not title and ":" in clean_desc and len(clean_desc.split(":")[0]) < 60:
                    parts = clean_desc.split(":", 1)
                    title = parts[0].strip()
                    clean_desc = parts[1].strip()

            # Rule: Only convert to a StandardRecord if it has an official standard ID,
            # or explicit structural labels (title, description, concept, etc.),
            # or clear competency language (e.g. "students will", "objective").
            # Generic narrative paragraphs without any standard attributes are logged as unparsed.
            has_structural_attrs = bool(std_id or attrs.get("title") or attrs.get("concept") or attrs.get("boundary_statement"))
            has_competency_intent = bool(re.search(r"\b(students will|swbat|objective|standard|competency)\b", clean_desc, re.IGNORECASE)) if clean_desc else False

            if not (has_structural_attrs or has_competency_intent):
                unparsed.append({
                    "page": page.page_number,
                    "block_index": block_idx,
                    "reason": "Narrative paragraph lacking standard identifier or structural labels",
                    "raw_text": block[:120]
                })
                continue

            if not clean_desc:
                unparsed.append({
                    "page": page.page_number,
                    "block_index": block_idx,
                    "reason": "Empty description after cleaning",
                    "raw_text": block[:120]
                })
                continue

            record_id = _generate_record_id(doc.filename, page.page_number, block)

            record = StandardRecord(
                record_id=record_id,
                standard_id=std_id,
                title=title or attrs.get("title"),
                description=clean_desc,
                grade_or_level=attrs.get("grade_or_level"),
                concept=attrs.get("concept"),
                subconcept=attrs.get("subconcept"),
                boundary_statement=attrs.get("boundary_statement"),
                practices=attrs.get("practices", []),
                learning_objectives=attrs.get("learning_objectives", []),
                source_document=doc.filename,
                source_page=page.page_number,
                raw_text=block
            )
            records.append(record)

    # Exclude parent grouping headings whenever their subparts are present
    subpart_parents = {
        s.standard_id.split("(")[0]
        for s in records
        if s.standard_id and "(" in s.standard_id and s.standard_id.endswith(")")
    }
    if subpart_parents:
        records = [s for s in records if not (s.standard_id and s.standard_id in subpart_parents)]

    parse_result = StandardsParseResult(
        source_document=doc.filename,
        total_parsed=len(records),
        standards=records,
        unparsed_blocks=unparsed,
        source_hash=doc.document_hash,
        page_count=len(doc.pages),
        standards_with_id=sum(1 for s in records if s.standard_id),
        standards_without_id=sum(1 for s in records if not s.standard_id)
    )
    if save_to_active_cache and parse_result.total_parsed > 0:
        save_active_standards(
            parse_result=parse_result,
            source_hash=doc.document_hash,
            is_pasted=is_pasted
        )
    return parse_result



# ============================================================================
# Active Standards Cache (Phase 3)
# ============================================================================

ACTIVE_STANDARDS_CACHE_PATH = config.PROCESSED_DIR / "active_standards.json"


def save_active_standards(
    parse_result: StandardsParseResult,
    source_hash: str,
    is_pasted: bool = False
) -> Path:
    """Persist parsed standards to the active standards JSON cache with complete provenance.

    Args:
        parse_result: Successfully parsed StandardsParseResult.
        source_hash: SHA-256 hash of the original source content.
        is_pasted: Whether the source was pasted text.

    Returns:
        Path to the saved cache file.
    """
    std_with_id = sum(1 for s in parse_result.standards if s.standard_id)
    std_without_id = len(parse_result.standards) - std_with_id

    cache_data = {
        "source_document": parse_result.source_document,
        "source_hash": source_hash,
        "is_pasted": is_pasted,
        "total_standards": parse_result.total_parsed,
        "standards_with_id": std_with_id,
        "standards_without_id": std_without_id,
        "page_count": parse_result.page_count,
        "unparsed_blocks_count": len(parse_result.unparsed_blocks),
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "standards": [std.model_dump() for std in parse_result.standards]
    }
    ACTIVE_STANDARDS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_STANDARDS_CACHE_PATH.write_text(
        json.dumps(cache_data, indent=2, default=str),
        encoding="utf-8"
    )
    return ACTIVE_STANDARDS_CACHE_PATH


def load_active_standards(expected_hash: Optional[str] = None) -> Optional[dict]:
    """Load the active standards cache from disk, optionally verifying document hash.

    Args:
        expected_hash: If provided, returns None if the cached source_hash does not match.

    Returns:
        Parsed cache dictionary if file exists and matches hash, None otherwise.
    """
    if not ACTIVE_STANDARDS_CACHE_PATH.exists():
        return None
    raw = ACTIVE_STANDARDS_CACHE_PATH.read_text(encoding="utf-8")
    data = json.loads(raw)
    if expected_hash and data.get("source_hash") != expected_hash:
        return None
    return data


def load_active_standard_records(expected_hash: Optional[str] = None) -> Optional[List[StandardRecord]]:
    """Load parsed StandardRecord objects from the active standards cache.

    Returns:
        List of StandardRecord instances, or None if cache does not exist or hash mismatches.
    """
    cache = load_active_standards(expected_hash=expected_hash)
    if cache is None:
        return None
    records = []
    for entry in cache.get("standards", []):
        records.append(StandardRecord(**entry))
    return records
