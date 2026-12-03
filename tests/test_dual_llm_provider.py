"""Unit tests for Dual LLM Provider Integration (NVIDIA + Google Gemini).

Verifies:
1. Environment-driven provider switching via LLM_PROVIDER.
2. Shared LLM factory (get_shared_llm) returning correct model class.
3. Interface compliance for both NvidiaChatModel and GeminiChatModel.
4. Token mapping (max_tokens parameter across providers).
5. Missing API key validation raising clear, descriptive errors.
6. Mocked structured output generation for both providers using Pydantic schemas.
7. Explicit error propagation preventing false curriculum classifications.
8. Active model name and display resolution.
"""

from __future__ import annotations
import json
from unittest.mock import MagicMock, patch
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import config
from agents.llm_client import (
    GeminiChatModel,
    NvidiaChatModel,
    _convert_messages_to_gemini,
    get_shared_llm,
)
from agents.standards_comparator import LLMComparisonResponse
from agents.report_generator import ReportSynthesisSchema, PrioritizedGap, CurriculumRecommendation


class SimpleTestSchema(BaseModel):
    summary: str
    score: int = Field(ge=0, le=100)


def test_provider_selection_nvidia(monkeypatch):
    """Verify that LLM_PROVIDER=nvidia returns NvidiaChatModel."""
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    model = get_shared_llm()
    assert isinstance(model, NvidiaChatModel)
    assert model._llm_type == "nvidia_chat_model"
    assert config.get_active_provider() == "nvidia"


def test_provider_selection_gemini(monkeypatch):
    """Verify that LLM_PROVIDER=gemini returns GeminiChatModel."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    model = get_shared_llm()
    assert isinstance(model, GeminiChatModel)
    assert model._llm_type == "gemini_chat_model"
    assert config.get_active_provider() == "gemini"


def test_interface_compliance():
    """Verify that both models inherit from BaseChatModel and satisfy method contracts."""
    assert issubclass(NvidiaChatModel, BaseChatModel)
    assert issubclass(GeminiChatModel, BaseChatModel)

    nv = NvidiaChatModel(api_key="test-key")
    gm = GeminiChatModel(api_key="test-key")

    for m in (nv, gm):
        assert hasattr(m, "_generate")
        assert hasattr(m, "_agenerate")
        assert hasattr(m, "invoke_structured")
        assert hasattr(m, "invoke")
        assert hasattr(m, "ainvoke")


def test_token_mapping(monkeypatch):
    """Verify that custom max_tokens (e.g. 4096 for report generator) maps correctly."""
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    nv_model = get_shared_llm(max_tokens=4096)
    assert nv_model.max_tokens == 4096

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    gm_model = get_shared_llm(max_tokens=4096)
    assert gm_model.max_tokens == 4096


def test_missing_nvidia_api_key():
    """Verify that missing NVIDIA_API_KEY raises a descriptive ValueError."""
    model = NvidiaChatModel(api_key="")
    with pytest.raises(ValueError, match="NVIDIA_API_KEY is not set"):
        model.invoke([HumanMessage(content="Hello")])


def test_missing_gemini_api_key():
    """Verify that missing GEMINI_API_KEY raises a descriptive ValueError."""
    model = GeminiChatModel(api_key="")
    with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
        model.invoke([HumanMessage(content="Hello")])

    with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
        model.invoke_structured([HumanMessage(content="Hello")], SimpleTestSchema)


def test_convert_messages_to_gemini():
    """Verify conversion of LangChain messages to Gemini SDK system_instruction and contents."""
    messages = [
        SystemMessage(content="You are an expert evaluator."),
        HumanMessage(content="Check standard coverage."),
    ]
    sys_inst, contents = _convert_messages_to_gemini(messages)
    assert sys_inst == "You are an expert evaluator."
    assert len(contents) == 1
    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "Check standard coverage."


def test_nvidia_invoke_structured_mocked():
    """Verify NvidiaChatModel.invoke_structured parses Pydantic schemas via mocked HTTP."""
    model = NvidiaChatModel(api_key="mock-key")

    mock_json_content = json.dumps({
        "standard_id": "E5-DAT-DC-09",
        "status": "Partially Covered",
        "explanation": "Simulation trials demonstrate data collection.",
        "supported_aspects": ["Data collection via simulation"],
        "missing_aspects": ["Spreadsheets and sorting"],
        "cited_chunk_ids": ["c0056"]
    })

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{
            "message": {
                "content": f"```json\n{mock_json_content}\n```"
            },
            "finish_reason": "stop"
        }],
        "model": "nvidia/nemotron-3-ultra-550b-a55b"
    }

    with patch("httpx.Client.post", return_value=mock_resp):
        res = model.invoke_structured(
            messages=[HumanMessage(content="Evaluate")],
            schema=LLMComparisonResponse
        )
        assert isinstance(res, LLMComparisonResponse)
        assert res.standard_id == "E5-DAT-DC-09"
        assert res.status == "Partially Covered"
        assert "c0056" in res.cited_chunk_ids


def test_gemini_invoke_structured_mocked():
    """Verify GeminiChatModel.invoke_structured parses Pydantic schemas via mocked GenAI client."""
    model = GeminiChatModel(api_key="mock-gemini-key")

    mock_json_content = json.dumps({
        "standard_id": "E5-PRO-RD-07",
        "status": "Partially Covered",
        "explanation": "In-code comment blocks demonstrate embedded documentation.",
        "supported_aspects": ["Comment blocks in code"],
        "missing_aspects": ["Formal external specification"],
        "cited_chunk_ids": ["c0045"]
    })

    mock_response = MagicMock()
    mock_response.text = mock_json_content

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    with patch("google.genai.Client", return_value=mock_client):
        res = model.invoke_structured(
            messages=[
                SystemMessage(content="You are an evaluator."),
                HumanMessage(content="Evaluate standard.")
            ],
            schema=LLMComparisonResponse
        )
        assert isinstance(res, LLMComparisonResponse)
        assert res.standard_id == "E5-PRO-RD-07"
        assert res.status == "Partially Covered"
        assert res.cited_chunk_ids == ["c0045"]


def test_gemini_report_synthesis_structured_mocked():
    """Verify GeminiChatModel parses ReportSynthesisSchema with recommendations."""
    model = GeminiChatModel(api_key="mock-gemini-key")

    mock_synthesis = json.dumps({
        "prioritized_gaps": [
            {
                "standard_id": "E5-SYS-HW-12",
                "priority": "High",
                "missing_aspects": ["Hardware-software interaction"],
                "pedagogical_rationale": "Hardware architecture is foundational."
            }
        ],
        "recommendations": [
            {
                "recommendation_id": "REC-01",
                "title": "Develop Computing Systems Architecture Unit",
                "target_standards": ["E5-SYS-HW-12"],
                "action_plan": "Create physical computing exercises with input/output devices.",
                "suggested_topics": ["Hardware Components", "Input Processing Output"],
                "estimated_effort": "High"
            }
        ]
    })

    mock_response = MagicMock()
    mock_response.text = mock_synthesis

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    with patch("google.genai.Client", return_value=mock_client):
        res = model.invoke_structured(
            messages=[HumanMessage(content="Synthesize report.")],
            schema=ReportSynthesisSchema
        )
        assert isinstance(res, ReportSynthesisSchema)
        assert len(res.prioritized_gaps) == 1
        assert res.prioritized_gaps[0].standard_id == "E5-SYS-HW-12"
        assert len(res.recommendations) == 1
        assert res.recommendations[0].recommendation_id == "REC-01"


def test_gemini_api_error_propagation():
    """Verify that Gemini API network failures raise an explicit RuntimeError identifying the model."""
    model = GeminiChatModel(api_key="mock-gemini-key")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = ConnectionError("Connection refused by Gemini API")

    with patch("google.genai.Client", return_value=mock_client):
        with pytest.raises(RuntimeError, match="Gemini API Error"):
            model.invoke([HumanMessage(content="Test call")])


def test_active_model_name_and_display(monkeypatch):
    """Verify dynamic model name and display resolution based on LLM_PROVIDER."""
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    assert config.get_active_provider() == "nvidia"
    assert config.get_active_model_name() == config.NVIDIA_MODEL
    assert "NVIDIA" in config.get_active_model_display_name()

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert config.get_active_provider() == "gemini"
    assert config.get_active_model_name() == config.GEMINI_MODEL
    assert "Gemini" in config.get_active_model_display_name()

