"""AWS Bedrock Embedding Provider using Amazon Titan Text Embeddings V2.

Uses boto3 Bedrock Runtime API (`invoke_model`) for dense document and query
embeddings while generating deterministic lexical sparse weights so hybrid
retrieval (dense + BM25 sparse + RRF) and guardrails operate exclusively
through AWS Bedrock.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)


class BedrockEmbeddingError(RuntimeError):
    """Base error raised for AWS Bedrock embedding failures."""

    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        status_code: Optional[int] = None,
        original_error: Optional[Exception] = None,
    ):
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code
        self.original_error = original_error


class BedrockConfigurationError(BedrockEmbeddingError):
    """Raised when Bedrock model ID, region, or vector dimensions are invalid/missing."""


class BedrockAuthenticationError(BedrockEmbeddingError):
    """Raised when AWS credentials are missing, invalid, expired, or unauthorized."""


class BedrockThrottlingError(BedrockEmbeddingError):
    """Raised when Bedrock throttles requests beyond the configured retry budget."""


class BedrockServiceError(BedrockEmbeddingError):
    """Raised when AWS Bedrock returns a service, validation, or network error."""


class BedrockResponseValidationError(BedrockEmbeddingError):
    """Raised when a Bedrock response payload is malformed or fails dimension checks."""


_AUTH_ERROR_CODES = {
    "AccessDeniedException",
    "ExpiredTokenException",
    "InvalidSignatureException",
    "InvalidClientTokenId",
    "SignatureDoesNotMatch",
    "UnrecognizedClientException",
}

_THROTTLE_ERROR_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "LimitExceededException",
    "ProvisionedThroughputExceededException",
}

_TRANSIENT_SERVICE_CODES = {
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
}


def _sort_sparse_weights(weights: Dict[int, float]) -> Tuple[List[int], List[float]]:
    """Sort sparse token indices ascending for Qdrant compatibility."""
    sorted_pairs = sorted(weights.items(), key=lambda item: item[0])
    return [p[0] for p in sorted_pairs], [p[1] for p in sorted_pairs]


def compute_deterministic_sparse_vector(text: str) -> Tuple[List[int], List[float]]:
    """Compute a deterministic lexical sparse vector for hybrid Qdrant keyword search.

    Uses Blake2b 31-bit hashing so token IDs are stable across Python processes
    and preserves compound identifiers (e.g. 'E5-PRO-VD-06', '5.GR.C.4', 'RI.5.1')
    alongside individual sub-tokens.
    """
    cleaned = (text or "").lower().strip()
    if not cleaned:
        return [], []

    # Preserve full standard codes / hyphenated tokens plus alphanumeric subwords
    code_tokens = re.findall(r"\b[a-z0-9]+(?:[.-][a-z0-9]+)+\b", cleaned)
    word_tokens = re.findall(r"\b[a-z0-9]{2,}\b", cleaned)
    all_tokens = code_tokens + word_tokens
    if not all_tokens:
        return [], []

    counts = Counter(all_tokens)
    weights: Dict[int, float] = {}
    for tok, freq in counts.items():
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
        token_id = (int.from_bytes(digest, "big") & 0x7FFFFFFE) + 1  # strictly >= 1
        tf_weight = 1.0 + math.log(freq)
        weights[token_id] = weights.get(token_id, 0.0) + float(tf_weight)

    return _sort_sparse_weights(weights)


class BedrockEmbeddingProvider:
    """Amazon Titan Text Embeddings V2 provider backed by boto3 Bedrock Runtime."""

    provider_name: str = "bedrock"
    tokenizer = None

    def __init__(
        self,
        model_id: Optional[str] = None,
        dimensions: Optional[int] = None,
        normalize: Optional[bool] = None,
        region_name: Optional[str] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_session_token: Optional[str] = None,
        client: Optional[Any] = None,
        max_retries: int = 2,
        base_retry_delay: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.model_id = (
            model_id
            or os.getenv("BEDROCK_EMBEDDING_MODEL_ID", config.BEDROCK_EMBEDDING_MODEL_ID)
        ).strip()
        if not self.model_id:
            raise BedrockConfigurationError("BEDROCK_EMBEDDING_MODEL_ID cannot be empty.")

        if dimensions is not None:
            self.dimensions = int(dimensions)
        else:
            raw_dims = os.getenv("BEDROCK_EMBEDDING_DIMENSIONS", str(config.BEDROCK_EMBEDDING_DIMENSIONS))
            try:
                self.dimensions = int(raw_dims)
            except ValueError as exc:
                raise BedrockConfigurationError(
                    f"Invalid BEDROCK_EMBEDDING_DIMENSIONS '{raw_dims}': must be one of {config.SUPPORTED_TITAN_DIMENSIONS}."
                ) from exc

        if self.dimensions not in config.SUPPORTED_TITAN_DIMENSIONS:
            raise BedrockConfigurationError(
                f"Unsupported Titan V2 embedding dimensions {self.dimensions}. "
                f"Supported values: {config.SUPPORTED_TITAN_DIMENSIONS}."
            )

        if normalize is not None:
            self.normalize = bool(normalize)
        else:
            raw_norm = os.getenv(
                "BEDROCK_EMBEDDING_NORMALIZE",
                "true" if config.BEDROCK_EMBEDDING_NORMALIZE else "false",
            )
            self.normalize = raw_norm.lower().strip() in ("1", "true", "yes")

        if region_name is not None:
            resolved_region = region_name
        elif "AWS_DEFAULT_REGION" in os.environ and os.environ["AWS_DEFAULT_REGION"].strip():
            resolved_region = os.environ["AWS_DEFAULT_REGION"]
        elif "AWS_REGION" in os.environ and os.environ["AWS_REGION"].strip():
            resolved_region = os.environ["AWS_REGION"]
        elif "AWS_DEFAULT_REGION" in os.environ or "AWS_REGION" in os.environ:
            # Explicitly overridden to empty string in environment (e.g. tests)
            resolved_region = ""
        else:
            resolved_region = config.AWS_DEFAULT_REGION
        self.region_name = resolved_region.strip()
        self._aws_access_key_id = (
            aws_access_key_id
            if aws_access_key_id is not None
            else os.getenv("AWS_ACCESS_KEY_ID", config.AWS_ACCESS_KEY_ID)
        ).strip()
        self._aws_secret_access_key = (
            aws_secret_access_key
            if aws_secret_access_key is not None
            else os.getenv("AWS_SECRET_ACCESS_KEY", config.AWS_SECRET_ACCESS_KEY)
        ).strip()
        self._aws_session_token = (
            aws_session_token if aws_session_token is not None else os.getenv("AWS_SESSION_TOKEN", "")
        ).strip()

        self._client = client
        self.max_retries = max(0, max_retries)
        self.base_retry_delay = max(0.0, base_retry_delay)
        self._sleep_fn = sleep_fn

    @property
    def model_name(self) -> str:
        """Expose model_name alias identifying the configured Bedrock embedding model."""
        return self.model_id

    def _get_client(self) -> Any:
        """Return injected or configured boto3 bedrock-runtime client.

        Supports two credential modes:
        1. Local development: explicit AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY (e.g. from .env).
        2. Production AWS deployment: when explicit keys are omitted, delegates to Boto3's
           default credential provider chain (IAM instance profile, ECS task role, EKS IRSA, etc.).
        """
        if self._client is not None:
            return self._client

        if not self.region_name:
            raise BedrockConfigurationError(
                "AWS region is not configured. Set AWS_DEFAULT_REGION (or AWS_REGION) before using Bedrock embeddings."
            )

        has_access_key = bool(self._aws_access_key_id)
        has_secret_key = bool(self._aws_secret_access_key)
        if has_access_key != has_secret_key:
            raise BedrockAuthenticationError(
                "Incomplete AWS credentials: both AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must be provided "
                "together, or leave both empty to use IAM roles / Boto3's default credential provider chain."
            )

        import boto3
        from botocore.config import Config as BotoConfig

        client_kwargs: Dict[str, Any] = {
            "service_name": "bedrock-runtime",
            "region_name": self.region_name,
            "config": BotoConfig(
                retries={"max_attempts": 1, "mode": "standard"},
                connect_timeout=10,
                read_timeout=30,
            ),
        }
        if has_access_key and has_secret_key:
            client_kwargs["aws_access_key_id"] = self._aws_access_key_id
            client_kwargs["aws_secret_access_key"] = self._aws_secret_access_key
            if self._aws_session_token:
                client_kwargs["aws_session_token"] = self._aws_session_token

        self._client = boto3.client(**client_kwargs)
        return self._client

    def _build_request_body(self, text: str) -> str:
        """Construct Titan Text Embeddings V2 JSON request payload."""
        payload = {
            "inputText": text,
            "dimensions": self.dimensions,
            "normalize": self.normalize,
        }
        return json.dumps(payload)

    def _parse_and_validate_response(self, raw_response: Any) -> np.ndarray:
        """Validate Bedrock Runtime response payload and embedding dimensions."""
        if not isinstance(raw_response, dict) or "body" not in raw_response:
            raise BedrockResponseValidationError(
                "Malformed Bedrock response: missing 'body' stream."
            )

        body_obj = raw_response["body"]
        raw_bytes = body_obj.read() if hasattr(body_obj, "read") else body_obj
        if isinstance(raw_bytes, bytes):
            raw_text = raw_bytes.decode("utf-8", errors="replace")
        elif isinstance(raw_bytes, str):
            raw_text = raw_bytes
        else:
            raise BedrockResponseValidationError(
                f"Malformed Bedrock response body type: {type(raw_bytes).__name__}."
            )

        try:
            data = json.loads(raw_text)
        except (json.JSONDecodeError, TypeError) as exc:
            raise BedrockResponseValidationError(
                f"Malformed Bedrock JSON response: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise BedrockResponseValidationError(
                f"Expected JSON object from Bedrock, got {type(data).__name__}."
            )

        embedding = data.get("embedding")
        if embedding is None and isinstance(data.get("embeddingsByType"), dict):
            embedding = data["embeddingsByType"].get("float")

        if not isinstance(embedding, list) or not embedding:
            raise BedrockResponseValidationError(
                "Bedrock response missing non-empty 'embedding' vector."
            )

        if len(embedding) != self.dimensions:
            raise BedrockResponseValidationError(
                f"Embedding dimension mismatch: expected {self.dimensions}, got {len(embedding)}."
            )

        for val in embedding:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise BedrockResponseValidationError(
                    "Bedrock embedding vector contains non-numeric values."
                )

        arr = np.asarray(embedding, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise BedrockResponseValidationError(
                "Bedrock embedding vector contains NaN or Inf values."
            )

        if self.normalize and float(np.linalg.norm(arr)) == 0.0:
            raise BedrockResponseValidationError(
                "Normalized Bedrock embedding vector has zero norm."
            )

        return arr

    def _invoke_single_embedding(self, text: str) -> np.ndarray:
        """Invoke Bedrock Runtime API for a single text with bounded retry handling."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text for Bedrock embedding cannot be empty.")

        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError, PartialCredentialsError

        client = self._get_client()
        body_json = self._build_request_body(text.strip())

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.invoke_model(
                    modelId=self.model_id,
                    body=body_json,
                    contentType="application/json",
                    accept="application/json",
                )
                return self._parse_and_validate_response(response)
            except (BedrockAuthenticationError, BedrockConfigurationError, BedrockResponseValidationError):
                raise
            except (NoCredentialsError, PartialCredentialsError) as exc:
                raise BedrockAuthenticationError(
                    f"AWS Bedrock credentials missing or incomplete: {exc}",
                    original_error=exc,
                ) from exc
            except ClientError as exc:
                last_error = exc
                err_info = exc.response.get("Error", {}) if hasattr(exc, "response") and isinstance(exc.response, dict) else {}
                meta = exc.response.get("ResponseMetadata", {}) if hasattr(exc, "response") and isinstance(exc.response, dict) else {}
                code = err_info.get("Code", "")
                msg = err_info.get("Message", str(exc))
                http_status = meta.get("HTTPStatusCode")

                if code in _AUTH_ERROR_CODES or http_status in (401, 403):
                    raise BedrockAuthenticationError(
                        f"AWS Bedrock authentication/authorization failed ({code}): {msg}",
                        error_code=code,
                        status_code=http_status,
                        original_error=exc,
                    ) from exc

                if code in _THROTTLE_ERROR_CODES or http_status == 429:
                    if attempt < self.max_retries:
                        delay = (self.base_retry_delay * (2 ** attempt)) + random.uniform(0.05, 0.25)
                        logger.warning(
                            f"Bedrock throttled ({code}). Retrying attempt {attempt + 1}/{self.max_retries} in {delay:.2f}s."
                        )
                        self._sleep_fn(delay)
                        continue
                    raise BedrockThrottlingError(
                        f"AWS Bedrock throttling persisted after {self.max_retries + 1} attempts ({code}): {msg}",
                        error_code=code,
                        status_code=http_status,
                        original_error=exc,
                    ) from exc

                if code in _TRANSIENT_SERVICE_CODES or (http_status is not None and http_status >= 500):
                    if attempt < self.max_retries:
                        delay = self.base_retry_delay * (2 ** attempt)
                        logger.warning(
                            f"Bedrock transient service error ({code}). Retrying attempt {attempt + 1}/{self.max_retries} in {delay:.2f}s."
                        )
                        self._sleep_fn(delay)
                        continue

                raise BedrockServiceError(
                    f"AWS Bedrock service error ({code or http_status}): {msg}",
                    error_code=code,
                    status_code=http_status,
                    original_error=exc,
                ) from exc
            except BotoCoreError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    delay = self.base_retry_delay * (2 ** attempt)
                    logger.warning(
                        f"Bedrock connection/SDK error: {exc}. Retrying attempt {attempt + 1}/{self.max_retries} in {delay:.2f}s."
                    )
                    self._sleep_fn(delay)
                    continue
                raise BedrockServiceError(
                    f"AWS Bedrock client/connection error after {self.max_retries + 1} attempts: {exc}",
                    original_error=exc,
                ) from exc

        raise BedrockServiceError(
            f"AWS Bedrock embedding request failed: {last_error}",
            original_error=last_error,
        )

    def embed_document(self, text: str) -> np.ndarray:
        """Generate a dense embedding vector for a single course document chunk."""
        return self._invoke_single_embedding(text)

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Generate dense embedding vectors for a batch of course document chunks."""
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        vectors = [self.embed_document(t) for t in texts]
        return np.vstack(vectors).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a dense embedding vector for a single search query."""
        return self._invoke_single_embedding(query)

    def embed_queries(self, queries: List[str]) -> np.ndarray:
        """Generate dense embedding vectors for a batch of search queries."""
        if not queries:
            return np.empty((0, self.dimensions), dtype=np.float32)
        vectors = [self.embed_query(q) for q in queries]
        return np.vstack(vectors).astype(np.float32)

    def encode_corpus(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Tuple[List[int], List[float]]]]:
        """Encode course passages into Titan V2 dense vectors and deterministic sparse vectors."""
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32), []
        dense_vecs = self.embed_documents(texts)
        sparse_vecs = [compute_deterministic_sparse_vector(t) for t in texts]
        return dense_vecs, sparse_vecs

    def encode_queries(
        self,
        queries: List[str],
        batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Tuple[List[int], List[float]]]]:
        """Encode search queries into Titan V2 dense vectors and deterministic sparse vectors."""
        if not queries:
            return np.empty((0, self.dimensions), dtype=np.float32), []
        dense_vecs = self.embed_queries(queries)
        sparse_vecs = [compute_deterministic_sparse_vector(q) for q in queries]
        return dense_vecs, sparse_vecs
