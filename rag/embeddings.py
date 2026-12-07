"""Embedding engine factory for AWS Bedrock Amazon Titan Text Embeddings V2."""

from __future__ import annotations

from typing import Optional

import config
from rag.bedrock_embeddings import BedrockEmbeddingProvider


def get_embedding_engine(provider: Optional[str] = None) -> BedrockEmbeddingProvider:
    """Return the sole supported embedding provider (AWS Bedrock Titan Text Embeddings V2).

    Raises ValueError for any provider other than 'bedrock', with no fallback.
    """
    if provider is not None:
        normalized = provider.lower().strip()
        if normalized != "bedrock":
            raise ValueError(
                f"Unsupported embedding provider '{provider}'. "
                "Only 'bedrock' (AWS Bedrock Amazon Titan Text Embeddings V2) is supported."
            )
    else:
        config.get_active_embedding_provider()

    return BedrockEmbeddingProvider()
