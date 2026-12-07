"""Unit and integration tests for AWS Bedrock Titan Text Embeddings V2 integration.

All AWS calls are strictly mocked (no live Bedrock requests or AWS credentials required).
Verifies:
  1. Bedrock-only provider selection, .env configuration helpers, and rejection of legacy/unsupported providers
  2. No automatic AWS authentication when credentials/region are absent
  3. Document and query embedding payloads, dimension validation, and response validation
  4. AWS error handling (authentication, throttling retries, transient/non-retryable service errors)
  5. ChromaDB collection isolation and mismatch protection preventing mixing legacy & Titan vectors
  6. End-to-end hybrid retrieval (dense + BM25 sparse + RRF + Phase 2 guardrails) with mocked Bedrock
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import chromadb
from chromadb.config import Settings
import numpy as np
import pytest
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

import config
from mcp_integration.tools import handle_search_course_content
from rag.bedrock_embeddings import (
    BedrockAuthenticationError,
    BedrockConfigurationError,
    BedrockEmbeddingProvider,
    BedrockResponseValidationError,
    BedrockServiceError,
    BedrockThrottlingError,
    compute_deterministic_sparse_vector,
)
from rag.chunker import CourseChunk
from rag.embeddings import get_embedding_engine
from rag.guardrails import filter_and_validate_retrieval
from rag.indexer import CourseIndexer, EmbeddingProviderMismatchError
from rag.rag_pipeline import AtlasRAGPipeline


def _mock_bedrock_response(vector: list[float], token_count: int = 8) -> dict:
    payload = json.dumps({"embedding": vector, "inputTextTokenCount": token_count}).encode("utf-8")
    return {"body": io.BytesIO(payload)}


def _unit_vector(dim: int, active_idx: int = 0) -> list[float]:
    arr = np.zeros(dim, dtype=np.float32)
    arr[active_idx % dim] = 1.0
    return arr.tolist()


# ============================================================================
# 1. Configuration, Provider Selection & No Silent Fallback
# ============================================================================

def test_embedding_provider_selection_and_validation(monkeypatch):
    for rejected in ("bge_m3", "bge-m3", "unknown_provider", ""):
        monkeypatch.setenv("EMBEDDING_PROVIDER", rejected)
        with pytest.raises(ValueError, match="Unsupported EMBEDDING_PROVIDER"):
            config.get_active_embedding_provider()

    monkeypatch.setenv("EMBEDDING_PROVIDER", "bedrock")
    monkeypatch.setenv("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
    monkeypatch.setenv("BEDROCK_EMBEDDING_DIMENSIONS", "1024")
    assert config.get_active_embedding_provider() == "bedrock"
    assert config.get_active_embedding_model_id() == "amazon.titan-embed-text-v2:0"
    assert config.get_active_embedding_dimensions() == 1024
    bedrock_coll = config.get_chroma_collection_name()
    assert bedrock_coll != config.CHROMA_COLLECTION_NAME
    assert "bedrock" in bedrock_coll
    assert "1024" in bedrock_coll

    monkeypatch.setenv("EMBEDDING_PROVIDER", "bedrock")
    monkeypatch.setenv("BEDROCK_EMBEDDING_DIMENSIONS", "768")
    with pytest.raises(ValueError, match="Unsupported Titan V2 embedding dimension"):
        config.get_active_embedding_dimensions()


def test_env_example_contains_required_aws_bedrock_keys():
    env_example = Path(".env.example").read_text(encoding="utf-8")
    for key in (
        "EMBEDDING_PROVIDER=bedrock",
        "AWS_ACCESS_KEY_ID=",
        "AWS_SECRET_ACCESS_KEY=",
        "AWS_DEFAULT_REGION=",
        "BEDROCK_EMBEDDING_MODEL_ID=amazon.titan-embed-text-v2:0",
        "BEDROCK_EMBEDDING_DIMENSIONS=1024",
        "BEDROCK_EMBEDDING_NORMALIZE=true",
    ):
        assert key in env_example


def test_get_embedding_engine_requires_bedrock_without_fallback(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "bedrock")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "")
    monkeypatch.setenv("AWS_REGION", "")

    engine = get_embedding_engine()
    assert isinstance(engine, BedrockEmbeddingProvider)
    assert engine.provider_name == "bedrock"
    assert engine.model_id == config.BEDROCK_EMBEDDING_MODEL_ID

    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        get_embedding_engine("bge_m3")

    # Invoking without credentials/region fails explicitly without any fallback
    with pytest.raises(BedrockConfigurationError):
        engine.embed_query("test query")


def test_partial_credentials_and_missing_region_fail_without_boto_client(monkeypatch):
    # 1. Missing region raises BedrockConfigurationError without constructing boto3 client
    monkeypatch.setenv("AWS_DEFAULT_REGION", "")
    monkeypatch.setenv("AWS_REGION", "")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "")

    with patch("boto3.client") as mock_boto_client:
        provider = BedrockEmbeddingProvider()
        with pytest.raises(BedrockConfigurationError, match="AWS region"):
            provider.embed_document("Course syllabus text.")
        mock_boto_client.assert_not_called()

    # 2. Partial explicit credentials fail fast without constructing boto3 client
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLEONLY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "")

    with patch("boto3.client") as mock_boto_client:
        provider = BedrockEmbeddingProvider()
        with pytest.raises(BedrockAuthenticationError, match="Incomplete AWS credentials"):
            provider.embed_document("Course syllabus text.")
        mock_boto_client.assert_not_called()


def test_local_env_explicit_credentials_configuration_mocked(monkeypatch):
    """Local development mode: explicit .env keys are passed to boto3 bedrock-runtime client."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "bedrock")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "test-session-token")

    mock_runtime = MagicMock()
    mock_runtime.invoke_model.return_value = _mock_bedrock_response(_unit_vector(1024, 0))

    with patch("boto3.client", return_value=mock_runtime) as mock_boto_client:
        engine = get_embedding_engine()
        assert isinstance(engine, BedrockEmbeddingProvider)
        vec = engine.embed_query("local dev query")
        assert vec.shape == (1024,)

        mock_boto_client.assert_called_once()
        kwargs = mock_boto_client.call_args.kwargs
        assert kwargs["service_name"] == "bedrock-runtime"
        assert kwargs["region_name"] == "us-east-1"
        assert kwargs["aws_access_key_id"] == "test-access-key"
        assert kwargs["aws_secret_access_key"] == "test-secret-key"
        assert kwargs["aws_session_token"] == "test-session-token"


def test_iam_role_default_credential_chain_configuration_mocked(monkeypatch):
    """Production AWS mode: omits static keys so Boto3 uses IAM roles / default credential chain."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "bedrock")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "")

    mock_runtime = MagicMock()
    mock_runtime.invoke_model.return_value = _mock_bedrock_response(_unit_vector(1024, 1))

    with patch("boto3.client", return_value=mock_runtime) as mock_boto_client:
        engine = get_embedding_engine()
        assert isinstance(engine, BedrockEmbeddingProvider)
        vec = engine.embed_document("production iam role document")
        assert vec.shape == (1024,)

        mock_boto_client.assert_called_once()
        kwargs = mock_boto_client.call_args.kwargs
        assert kwargs["service_name"] == "bedrock-runtime"
        assert kwargs["region_name"] == "us-west-2"
        assert "aws_access_key_id" not in kwargs
        assert "aws_secret_access_key" not in kwargs
        assert "aws_session_token" not in kwargs

    # If default credential chain yields no credentials, raise BedrockAuthenticationError without fallback
    mock_no_creds_runtime = MagicMock()
    mock_no_creds_runtime.invoke_model.side_effect = NoCredentialsError()
    with patch("boto3.client", return_value=mock_no_creds_runtime):
        provider = BedrockEmbeddingProvider()
        with pytest.raises(BedrockAuthenticationError):
            provider.embed_query("missing iam role")


# ============================================================================
# 2. Mocked Document & Query Embedding + Dimension/Response Validation
# ============================================================================

def test_bedrock_document_and_query_embedding_mocked():
    mock_client = MagicMock()
    mock_client.invoke_model.side_effect = [
        _mock_bedrock_response(_unit_vector(1024, 0)),
        _mock_bedrock_response(_unit_vector(1024, 1)),
        _mock_bedrock_response(_unit_vector(1024, 0)),
    ]

    provider = BedrockEmbeddingProvider(
        model_id="amazon.titan-embed-text-v2:0",
        dimensions=1024,
        normalize=True,
        client=mock_client,
    )

    dense_docs, sparse_docs = provider.encode_corpus([
        "RI.5.1 Quote accurately from a text.",
        "5.GR.C.4 Measure volume using unit cubes.",
    ])
    assert dense_docs.shape == (2, 1024)
    assert len(sparse_docs) == 2
    assert sparse_docs[0][0] == sorted(sparse_docs[0][0])

    dense_q, sparse_q = provider.encode_queries(["Quote accurately RI.5.1"])
    assert dense_q.shape == (1, 1024)
    assert len(sparse_q) == 1
    assert sparse_q[0][0] == sorted(sparse_q[0][0])

    # Verify Titan V2 JSON request shape
    first_call_kwargs = mock_client.invoke_model.call_args_list[0].kwargs
    assert first_call_kwargs["modelId"] == "amazon.titan-embed-text-v2:0"
    sent_body = json.loads(first_call_kwargs["body"])
    assert sent_body == {
        "inputText": "RI.5.1 Quote accurately from a text.",
        "dimensions": 1024,
        "normalize": True,
    }


def test_bedrock_rejects_empty_text_and_malformed_responses():
    mock_client = MagicMock()
    provider = BedrockEmbeddingProvider(dimensions=512, client=mock_client)

    with pytest.raises(ValueError, match="cannot be empty"):
        provider.embed_document("   ")

    # 1. Wrong dimension returned by model
    mock_client.invoke_model.return_value = _mock_bedrock_response(_unit_vector(1024, 0))
    with pytest.raises(BedrockResponseValidationError, match="dimension mismatch"):
        provider.embed_query("valid query")

    # 2. Missing embedding field
    mock_client.invoke_model.return_value = {"body": io.BytesIO(b'{"inputTextTokenCount": 3}')}
    with pytest.raises(BedrockResponseValidationError, match="missing non-empty 'embedding'"):
        provider.embed_query("valid query")

    # 3. Malformed JSON
    mock_client.invoke_model.return_value = {"body": io.BytesIO(b"not-json")}
    with pytest.raises(BedrockResponseValidationError, match="Malformed Bedrock JSON"):
        provider.embed_query("valid query")

    # 4. Non-finite NaN / Inf values
    mock_client.invoke_model.return_value = {"body": io.BytesIO(b'{"embedding": [0.1, true]}')}
    with pytest.raises(BedrockResponseValidationError, match="dimension mismatch|non-numeric"):
        provider.embed_query("valid query")

    # 5. Zero-norm vector when normalize=True
    mock_client.invoke_model.return_value = _mock_bedrock_response([0.0] * 512)
    with pytest.raises(BedrockResponseValidationError, match="zero norm"):
        provider.embed_query("valid query")


# ============================================================================
# 3. AWS Authentication, Throttling & Service Error Handling
# ============================================================================

def test_bedrock_auth_error_raises_immediately_without_retries():
    mock_client = MagicMock()
    mock_client.invoke_model.side_effect = ClientError(
        error_response={
            "Error": {"Code": "AccessDeniedException", "Message": "User not authorized for bedrock:InvokeModel"},
            "ResponseMetadata": {"HTTPStatusCode": 403},
        },
        operation_name="InvokeModel",
    )
    sleeps: list[float] = []
    provider = BedrockEmbeddingProvider(client=mock_client, max_retries=2, sleep_fn=sleeps.append)

    with pytest.raises(BedrockAuthenticationError, match="AccessDeniedException"):
        provider.embed_query("test")
    assert mock_client.invoke_model.call_count == 1
    assert sleeps == []

    # NoCredentialsError from botocore also maps to BedrockAuthenticationError
    mock_client.invoke_model.side_effect = NoCredentialsError()
    with pytest.raises(BedrockAuthenticationError):
        provider.embed_query("test")


def test_bedrock_throttling_retries_and_raises_after_budget():
    throttle_err = ClientError(
        error_response={
            "Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"},
            "ResponseMetadata": {"HTTPStatusCode": 429},
        },
        operation_name="InvokeModel",
    )

    # 1. Recovers on retry
    mock_client = MagicMock()
    mock_client.invoke_model.side_effect = [
        throttle_err,
        _mock_bedrock_response(_unit_vector(1024, 2)),
    ]
    sleeps: list[float] = []
    provider = BedrockEmbeddingProvider(
        client=mock_client, max_retries=2, base_retry_delay=0.1, sleep_fn=sleeps.append
    )
    vec = provider.embed_query("recover after throttle")
    assert vec.shape == (1024,)
    assert mock_client.invoke_model.call_count == 2
    assert len(sleeps) == 1

    # 2. Exhausts retry budget -> raises BedrockThrottlingError
    mock_client.reset_mock()
    sleeps.clear()
    mock_client.invoke_model.side_effect = throttle_err
    with pytest.raises(BedrockThrottlingError, match="ThrottlingException"):
        provider.embed_query("always throttled")
    assert mock_client.invoke_model.call_count == 3
    assert len(sleeps) == 2


def test_bedrock_service_and_botocore_errors():
    mock_client = MagicMock()
    sleeps: list[float] = []
    provider = BedrockEmbeddingProvider(
        client=mock_client, max_retries=1, base_retry_delay=0.05, sleep_fn=sleeps.append
    )

    # Non-retryable ValidationException fails immediately
    mock_client.invoke_model.side_effect = ClientError(
        error_response={
            "Error": {"Code": "ValidationException", "Message": "Malformed inputText"},
            "ResponseMetadata": {"HTTPStatusCode": 400},
        },
        operation_name="InvokeModel",
    )
    with pytest.raises(BedrockServiceError, match="ValidationException"):
        provider.embed_document("bad input")
    assert mock_client.invoke_model.call_count == 1

    # Transient BotoCoreError retries once then raises BedrockServiceError
    mock_client.reset_mock()
    mock_client.invoke_model.side_effect = BotoCoreError()
    with pytest.raises(BedrockServiceError, match="client/connection error"):
        provider.embed_document("network glitch")
    assert mock_client.invoke_model.call_count == 2


# ============================================================================
# 4. Preventing Mixed Embeddings & Mismatched Retrieval in Qdrant
# ============================================================================

def test_prevents_mixing_legacy_and_bedrock_vectors_in_same_collection(tmp_path):
    chroma_dir = str(tmp_path / "chroma_mix")
    shared_collection = "shared_course_chunks"

    # 1. Seed a legacy non-Bedrock ChromaDB collection directly (simulating pre-migration data)
    raw_client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    legacy_col = raw_client.get_or_create_collection(
        name=shared_collection,
        metadata={
            "hnsw:space": "cosine",
            "embedding_provider": "legacy_provider",
            "embedding_model": "legacy/model",
            "embedding_dimensions": 1024,
        },
        embedding_function=None,
    )
    legacy_col.upsert(
        ids=["legacy_id_1"],
        embeddings=[_unit_vector(1024, 0)],
        documents=["Course lesson indexed using legacy embeddings."],
        metadatas=[{
            "course_id": "Course-1",
            "document_id": "doc_legacy",
            "document_version": 1,
            "is_active": True,
            "embedding_provider": "legacy_provider",
            "embedding_model": "legacy/model",
            "embedding_dimensions": 1024,
            "filename": "legacy_course.pdf",
            "chunk_id": "legacy_c1",
            "page_number": 1,
            "section_heading": "Lesson 1",
            "chunk_index": 0,
            "document_hash": "hash_legacy",
            "token_count": 8,
            "char_count": 48,
        }],
    )

    # 2. Attempting to instantiate CourseIndexer with non-bedrock provider is rejected
    with pytest.raises(EmbeddingProviderMismatchError, match="Unsupported embedding provider"):
        CourseIndexer(
            chroma_path=chroma_dir,
            collection_name="rejected_col",
            vector_dim=1024,
            embedding_provider="bge_m3",
            embedding_model="BAAI/bge-m3",
        )

    # 3. Attempting to open/upsert Bedrock Titan chunks into the legacy collection must fail
    with pytest.raises(EmbeddingProviderMismatchError, match="incompatible with active provider"):
        CourseIndexer(
            chroma_path=chroma_dir,
            collection_name=shared_collection,
            vector_dim=1024,
            embedding_provider="bedrock",
            embedding_model="amazon.titan-embed-text-v2:0",
        )


def test_prevents_retrieval_when_configured_provider_mismatches_indexed_vectors(tmp_path):
    chroma_dir = str(tmp_path / "chroma_mismatch")
    collection = "legacy_indexed_collection"

    # Seed collection with untagged legacy vector metadata directly via ChromaDB client
    raw_client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    legacy_col = raw_client.get_or_create_collection(
        name=collection,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    legacy_col.upsert(
        ids=["legacy_pt_1"],
        embeddings=[_unit_vector(1024, 0)],
        documents=["Unit 1 covers informational text analysis and quoting."],
        metadatas=[{
            "course_id": "Course-Legacy",
            "document_id": "doc_1",
            "document_version": 1,
            "is_active": True,
            "filename": "legacy.pdf",
            "chunk_id": "c_legacy",
            "page_number": 1,
            "section_heading": "Unit 1",
            "chunk_index": 0,
            "document_hash": "hash_1",
            "token_count": 10,
            "char_count": 55,
        }],
    )

    mock_client = MagicMock()
    bedrock_engine = BedrockEmbeddingProvider(dimensions=1024, client=mock_client)

    # 1. Opening via CourseIndexer rejects untagged legacy metadata immediately
    with pytest.raises(EmbeddingProviderMismatchError, match="Embedding provider mismatch"):
        indexer = CourseIndexer(
            chroma_path=chroma_dir,
            collection_name=collection,
            vector_dim=1024,
            embedding_provider="bedrock",
            embedding_model="amazon.titan-embed-text-v2:0",
        )
        indexer.validate_collection_embedding_compatibility(
            expected_provider="bedrock",
            expected_model="amazon.titan-embed-text-v2:0",
            expected_dimensions=1024,
            course_id="Course-Legacy",
        )

    # 2. Querying via AtlasCourseRetriever also rejects untagged legacy vectors before calling Bedrock
    from rag.retriever import AtlasCourseRetriever

    retriever = AtlasCourseRetriever(
        collection=legacy_col,
        chroma_client=raw_client,
        embedding_engine=bedrock_engine,
        course_id="Course-Legacy",
        collection_name=collection,
    )
    with pytest.raises(EmbeddingProviderMismatchError, match="Cannot retrieve"):
        retriever.hybrid_search("informational text analysis", top_k=3)

    # Should not even call Bedrock to embed the query on provider mismatch
    mock_client.invoke_model.assert_not_called()

    # Via MCP tool handler with a mismatched pipeline, mismatch surfaces as ERROR (never NO_RELEVANT_EVIDENCE_FOUND)
    mismatched_pipeline = MagicMock()
    mismatched_pipeline.get_retriever.return_value = retriever
    mcp_res = handle_search_course_content(
        query="informational text analysis",
        course_id="Course-Legacy",
        pipeline=mismatched_pipeline,
    )
    assert mcp_res["status"] == "ERROR"
    assert "Cannot retrieve" in mcp_res["message"]


def test_pipeline_rejects_engine_without_explicit_bedrock_metadata(tmp_path):
    class _AmbiguousEngine:
        def encode_corpus(self, texts, batch_size=None):
            return np.zeros((len(texts), 1024), dtype=np.float32), []

        def encode_queries(self, queries, batch_size=None):
            return np.zeros((len(queries), 1024), dtype=np.float32), []

    with pytest.raises(EmbeddingProviderMismatchError, match="provider_name"):
        AtlasRAGPipeline(
            chroma_path=str(tmp_path / "chroma_ambiguous"),
            embedding_engine=_AmbiguousEngine(),
        )


# ============================================================================
# 5. End-to-End Hybrid Retrieval with Mocked Bedrock + Guardrails
# ============================================================================

def test_end_to_end_bedrock_pipeline_hybrid_retrieval_and_guardrails(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "bedrock")
    monkeypatch.setenv("BEDROCK_EMBEDDING_DIMENSIONS", "1024")

    mock_boto_client = MagicMock()

    def dynamic_invoke(modelId, body, contentType, accept):
        text = json.loads(body)["inputText"].lower()
        vec = np.zeros(1024, dtype=np.float32)
        if "volume" in text or "cube" in text or "5.gr.c.4" in text:
            vec[0] = 1.0
        elif "quote" in text or "ri.5.1" in text:
            vec[1] = 1.0
        else:
            vec[2] = 1.0
        return _mock_bedrock_response(vec.tolist())

    mock_boto_client.invoke_model.side_effect = dynamic_invoke
    bedrock_engine = BedrockEmbeddingProvider(dimensions=1024, client=mock_boto_client)

    qdrant_dir = str(tmp_path / "qdrant_bedrock_e2e")
    pipeline = AtlasRAGPipeline(qdrant_path=qdrant_dir, embedding_engine=bedrock_engine)

    try:
        assert "bedrock" in pipeline.indexer.collection_name

        idx_res = pipeline.index_course_document(
            source=(
                "Lesson 1: Students measure volume of solid figures using unit cubes (5.GR.C.4) "
                "and record total cubic units in hands-on lab notebooks."
            ),
            course_id="Math-Bedrock-5",
            filename="math_volume.txt",
            is_pasted=True,
        )
        assert idx_res["status"] == "success"
        assert idx_res["chunks_indexed"] == 1

        # 1. Relevant query passes hybrid retrieval & guardrails
        mcp_hit = handle_search_course_content(
            query="5.GR.C.4 Measure volume of solid figures using unit cubes",
            course_id="Math-Bedrock-5",
            top_k=3,
            pipeline=pipeline,
        )
        assert mcp_hit["status"] == "SUCCESS"
        assert len(mcp_hit["evidence"]) == 1
        assert mcp_hit["evidence"][0]["dense_score"] >= 0.40
        assert mcp_hit["evidence"][0]["sparse_score"] > 0.0
        assert mcp_hit["evidence"][0]["coverage_proof"] is False

        # 2. Unrelated query returns NO_RELEVANT_EVIDENCE_FOUND
        mcp_miss = handle_search_course_content(
            query="Photosynthesis in green plant chloroplasts",
            course_id="Math-Bedrock-5",
            top_k=3,
            pipeline=pipeline,
        )
        assert mcp_miss["status"] == config.EVIDENCE_NO_MATCH_SENTINEL
        assert mcp_miss["evidence"] == []
    finally:
        pipeline.close()
