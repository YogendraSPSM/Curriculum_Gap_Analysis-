"""Centralized configuration for Atlas Project 8 - Phase 1 RAG Pipeline.

Holds all file paths, model parameters, chunking configurations,
Qdrant settings, and hybrid retrieval thresholds.
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

# Load local environment variables from .env
load_dotenv(PROJECT_ROOT / ".env")
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
CHROMA_DIR = DATA_DIR / "chroma"
QDRANT_DIR = DATA_DIR / "qdrant"  # Legacy migration reference (inactive)
REPORTS_DIR = DATA_DIR / "reports"

# Create standard directories if they do not exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ChromaDB Vector DB Settings
CHROMA_COLLECTION_NAME = "course_chunks"
QDRANT_COLLECTION_NAME = CHROMA_COLLECTION_NAME  # Legacy alias for migration reference
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_VECTOR_DIM = 1024

# Embedding Model Configuration (AWS Bedrock Amazon Titan Text Embeddings V2 only)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "bedrock").lower().strip()

# AWS Bedrock Embeddings Configuration (Amazon Titan Text Embeddings V2)
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_DEFAULT_REGION = (os.getenv("AWS_DEFAULT_REGION", "") or os.getenv("AWS_REGION", "")).strip()
BEDROCK_EMBEDDING_MODEL_ID = os.getenv("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0").strip()
BEDROCK_EMBEDDING_DIMENSIONS = int(os.getenv("BEDROCK_EMBEDDING_DIMENSIONS", "1024"))
BEDROCK_EMBEDDING_NORMALIZE = os.getenv("BEDROCK_EMBEDDING_NORMALIZE", "true").lower().strip() in (
    "1", "true", "yes"
)
SUPPORTED_TITAN_DIMENSIONS = (256, 512, 1024)

# Chunking Configuration (Tokenizer-aware)
CHUNK_SIZE = 750       # Target tokens
CHUNK_OVERLAP = 150    # Target token overlap

# Document Header / Footer Cleaning Thresholds
HEADER_MAX_RELATIVE_Y = 0.08  # Top 8% of page height
FOOTER_MIN_RELATIVE_Y = 0.92  # Bottom 8% of page height
REPETITION_THRESHOLD = 0.70   # Present on >= 70% of pages to be deemed noise

# Scanned PDF Detection
MIN_CHARS_PER_PAGE_THRESHOLD = 50

# Retrieval & Fusion Configuration
DENSE_CANDIDATE_LIMIT = 10
SPARSE_CANDIDATE_LIMIT = 10
FINAL_RETRIEVAL_K = 5
RRF_K = 60  # Smoothing constant for Reciprocal Rank Fusion

# Phase 2 Guardrails & Relevance Validation Settings
# Configurable and provisional baseline separating relevant (>0.60) from unrelated (<0.35)
DENSE_RELEVANCE_THRESHOLD = 0.40
ENABLE_RELEVANCE_FILTERING = True
EVIDENCE_NO_MATCH_SENTINEL = "NO_RELEVANT_EVIDENCE_FOUND"
MIN_CHUNK_TEXT_LENGTH = 25
ALLOWED_SCOPE_ACTIONS = [
    "curriculum_gap_analysis",
    "standards_lookup",
    "course_coverage_analysis",
]

# Dual LLM Provider Settings (Supported: "gemini", "nvidia")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "nvidia").lower().strip()

# Google Gemini Settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.1"))
GEMINI_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "2048"))
# Centralized application-level rate limiter: safe default 10 RPM (below Google project 15 RPM Free Tier limit)
GEMINI_REQUESTS_PER_MINUTE = int(os.getenv("GEMINI_REQUESTS_PER_MINUTE", "10"))

# Phase 4 NVIDIA LLM Settings
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_TEMPERATURE = float(os.getenv("NVIDIA_TEMPERATURE", "0.1"))
NVIDIA_MAX_TOKENS = int(os.getenv("NVIDIA_MAX_TOKENS", "2048"))


def get_active_provider() -> str:
    """Return the normalized active LLM provider name ('gemini' or 'nvidia').

    Raises ValueError if LLM_PROVIDER is set to an unsupported value,
    rather than silently falling back to a default provider.
    """
    provider = os.getenv("LLM_PROVIDER", LLM_PROVIDER).lower().strip()
    if provider in ("gemini", "nvidia"):
        return provider
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. "
        f"Supported providers are: 'gemini', 'nvidia'. "
        f"Set LLM_PROVIDER in your .env file to one of the supported values."
    )


def get_active_model_name() -> str:
    """Return the configured model name for the active provider."""
    provider = get_active_provider()
    if provider == "gemini":
        return os.getenv("GEMINI_MODEL", GEMINI_MODEL)
    return os.getenv("NVIDIA_MODEL", NVIDIA_MODEL)


def get_active_model_display_name() -> str:
    """Return human-readable display string for current active engine."""
    provider = get_active_provider()
    model = get_active_model_name()
    if provider == "gemini":
        return f"Google Gemini ({model})"
    return f"NVIDIA ({model})"


def get_active_embedding_provider() -> str:
    """Return the normalized active embedding provider ('bedrock' only).

    Raises ValueError for unsupported values rather than silently falling back.
    """
    raw = os.getenv("EMBEDDING_PROVIDER", EMBEDDING_PROVIDER).lower().strip()
    if raw == "bedrock":
        return "bedrock"
    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER '{raw}'. "
        "Only 'bedrock' (AWS Bedrock Amazon Titan Text Embeddings V2) is supported."
    )


def _validate_bedrock_provider(provider: Optional[str]) -> str:
    """Ensure any explicit provider argument strictly resolves to 'bedrock'."""
    if provider is None:
        return get_active_embedding_provider()
    normalized = provider.lower().strip()
    if normalized != "bedrock":
        raise ValueError(
            f"Unsupported embedding provider '{provider}'. "
            "Only 'bedrock' (AWS Bedrock Amazon Titan Text Embeddings V2) is supported."
        )
    return "bedrock"


def get_active_embedding_model_id(provider: Optional[str] = None) -> str:
    """Return the configured AWS Bedrock Titan embedding model identifier."""
    _validate_bedrock_provider(provider)
    model_id = os.getenv("BEDROCK_EMBEDDING_MODEL_ID", BEDROCK_EMBEDDING_MODEL_ID).strip()
    if not model_id:
        raise ValueError("BEDROCK_EMBEDDING_MODEL_ID cannot be empty.")
    return model_id


def get_active_embedding_dimensions(provider: Optional[str] = None) -> int:
    """Return dense vector dimensions for AWS Bedrock Titan Text Embeddings V2."""
    _validate_bedrock_provider(provider)
    raw_dims = os.getenv("BEDROCK_EMBEDDING_DIMENSIONS", str(BEDROCK_EMBEDDING_DIMENSIONS))
    try:
        dims = int(raw_dims)
    except ValueError as exc:
        raise ValueError(f"Invalid BEDROCK_EMBEDDING_DIMENSIONS '{raw_dims}': must be 256, 512, or 1024.") from exc
    if dims not in SUPPORTED_TITAN_DIMENSIONS:
        raise ValueError(
            f"Unsupported Titan V2 embedding dimension {dims}. Supported values: {SUPPORTED_TITAN_DIMENSIONS}."
        )
    return dims


def get_chroma_collection_name(
    provider: Optional[str] = None,
    dimensions: Optional[int] = None,
) -> str:
    """Return the Bedrock-isolated ChromaDB collection name (kept separate from legacy collections)."""
    active = _validate_bedrock_provider(provider)
    dims = dimensions if dimensions is not None else get_active_embedding_dimensions(active)
    if dims not in SUPPORTED_TITAN_DIMENSIONS:
        raise ValueError(
            f"Unsupported Titan V2 embedding dimension {dims}. Supported values: {SUPPORTED_TITAN_DIMENSIONS}."
        )
    model_slug = get_active_embedding_model_id(active).replace(":", "_").replace(".", "_").replace("-", "_")
    return f"{CHROMA_COLLECTION_NAME}_{active}_{model_slug}_{dims}"


def get_qdrant_collection_name(
    provider: Optional[str] = None,
    dimensions: Optional[int] = None,
) -> str:
    """Backwards-compatible alias delegating to get_chroma_collection_name."""
    return get_chroma_collection_name(provider=provider, dimensions=dimensions)


DEFAULT_CORS_ALLOWED_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def parse_cors_origins(raw_origins: object) -> list[str]:
    """Normalize and validate an explicit list or comma-separated string of CORS origins."""
    if isinstance(raw_origins, str):
        candidates = [item.strip() for item in raw_origins.split(",") if item.strip()]
    else:
        candidates = [str(item).strip() for item in raw_origins if str(item).strip()]

    normalized: list[str] = []
    for origin in candidates:
        clean = origin.rstrip("/")
        if clean == "*":
            raise ValueError(
                "Wildcard '*' is not permitted in CORS_ALLOWED_ORIGINS. Specify explicit origin URLs."
            )
        if clean not in normalized:
            normalized.append(clean)
    return normalized


def get_cors_allowed_origins() -> list[str]:
    """Return configured CORS origins from CORS_ALLOWED_ORIGINS, or local dev defaults."""
    raw = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
    if raw:
        return parse_cors_origins(raw)
    return list(DEFAULT_CORS_ALLOWED_ORIGINS)


