"""Agents package for Atlas Project 8 (Phase 4).

Contains the three core LangGraph agents:
  1. Content Mapper (agents.content_mapper)
  2. Standards Comparator (agents.standards_comparator)
  3. Report Generator (agents.report_generator)
along with the shared LLM client factory (agents.llm_client).
"""

from agents.llm_client import get_shared_llm, NvidiaChatModel, GeminiChatModel
from agents.content_mapper import content_mapper_node, map_course_content
from agents.standards_comparator import (
    standards_comparator_node,
    evaluate_single_standard,
    compare_standards_evidence,
)
from agents.report_generator import (
    report_generator_node,
    generate_gap_report,
)

__all__ = [
    "get_shared_llm",
    "NvidiaChatModel",
    "GeminiChatModel",
    "content_mapper_node",
    "map_course_content",
    "standards_comparator_node",
    "evaluate_single_standard",
    "compare_standards_evidence",
    "report_generator_node",
    "generate_gap_report",
]

