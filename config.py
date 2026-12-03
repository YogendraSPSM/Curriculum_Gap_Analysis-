"""Centralized configuration for Atlas Project 8 - Phase 1 RAG Pipeline.

Holds all file paths, model parameters, chunking configurations,
Qdrant settings, and hybrid retrieval thresholds.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

# Load local environment variables from .env
load_dotenv(PROJECT_ROOT / ".env")
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
QDRANT_DIR = DATA_DIR / "qdrant"
REPORTS_DIR = DATA_DIR / "reports"

# Create standard directories if they do not exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
QDRANT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Qdrant Vector DB Settings
QDRANT_COLLECTION_NAME = "course_chunks"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_VECTOR_DIM = 1024

# Embedding Model Configuration
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
# Conservative batch sizes: start CPU at 1 or 2 as requested
CPU_EMBEDDING_BATCH_SIZE = 2
GPU_EMBEDDING_BATCH_SIZE = 16
MAX_INPUT_LENGTH = 8192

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


