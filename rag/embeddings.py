"""Embedding generation engine using FlagEmbedding (BAAI/bge-m3).

Generates both dense (1024d) and sparse lexical token weights.
Enforces conservative CPU batch sizes, checks hardware resources,
uses native encode_corpus() and encode_queries(), and explicitly
sorts sparse token indices ascending for Qdrant compatibility.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import psutil
import torch

import config

logger = logging.getLogger(__name__)


def resolve_model_path(model_name: str) -> str:
    """Resolve model path to local HuggingFace cache snapshot if available."""
    if Path(model_name).exists():
        return str(Path(model_name).resolve())

    # Check local HuggingFace cache directory
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir_name = f"models--{model_name.replace('/', '--')}"
    snapshots_dir = cache_dir / model_dir_name / "snapshots"

    if snapshots_dir.exists():
        snapshots = [s for s in snapshots_dir.iterdir() if s.is_dir()]
        if snapshots:
            # Sort by modification time to pick the latest valid snapshot
            snapshots.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for s in snapshots:
                if (s / "config.json").exists() and ((s / "pytorch_model.bin").exists() or (s / "model.safetensors").exists()):
                    return str(s)

    return model_name


def sort_sparse_lexical_weights(lexical_weights: Dict[Union[int, str], float]) -> Tuple[List[int], List[float]]:
    """Sort sparse token weights by token ID ascending.

    Ensures compliance with Qdrant sparse vector indexing expectations.
    """
    sorted_pairs = sorted(lexical_weights.items(), key=lambda x: int(x[0]))
    indices = [int(p[0]) for p in sorted_pairs]
    values = [float(p[1]) for p in sorted_pairs]
    return indices, values


class EmbeddingEngine:
    """Singleton wrapper for FlagEmbedding BGEM3FlagModel."""

    _instance: Optional[EmbeddingEngine] = None
    _model = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(EmbeddingEngine, cls).__new__(cls)
        return cls._instance

    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL_NAME,
        batch_size: Optional[int] = None,
        use_fp16: Optional[bool] = None
    ):
        if self._model is not None:
            return

        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Check system resources to set safe batch size
        self.batch_size = self._determine_batch_size(batch_size)

        # FP16 is only beneficial and stable on CUDA
        self.use_fp16 = use_fp16 if use_fp16 is not None else (self.device == "cuda")

        logger.info(
            f"Initializing BGE-M3 on device='{self.device}', fp16={self.use_fp16}, "
            f"batch_size={self.batch_size}"
        )
        self._load_model()

    def _determine_batch_size(self, explicit_batch_size: Optional[int]) -> int:
        """Determine safe batch size considering CPU memory and GPU availability."""
        if explicit_batch_size is not None and explicit_batch_size > 0:
            return explicit_batch_size

        if self.device == "cuda":
            return config.GPU_EMBEDDING_BATCH_SIZE

        # CPU mode: start conservatively at 1 or 2 as requested
        total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        available_ram_gb = psutil.virtual_memory().available / (1024 ** 3)

        if available_ram_gb < 4.0:
            logger.warning(
                f"Low available RAM ({available_ram_gb:.1f} GB). Forcing CPU batch size to 1."
            )
            return 1
        return config.CPU_EMBEDDING_BATCH_SIZE

    def _load_model(self):
        """Load BGEM3FlagModel from FlagEmbedding using resolved path and devices."""
        try:
            from FlagEmbedding import BGEM3FlagModel
            resolved_path = resolve_model_path(self.model_name)
            logger.info(f"Loading BGEM3FlagModel from: {resolved_path}")
            self._model = BGEM3FlagModel(
                resolved_path,
                use_fp16=self.use_fp16,
                devices=self.device
            )
            logger.info("BGEM3FlagModel successfully loaded.")
        except Exception as e:
            logger.error(f"Failed to load FlagEmbedding model '{self.model_name}': {e}")
            raise

    @property
    def tokenizer(self):
        """Access underlying model tokenizer for token-aware chunking."""
        if self._model is not None and hasattr(self._model, "tokenizer"):
            return self._model.tokenizer
        return None

    def encode_corpus(
        self,
        texts: List[str],
        batch_size: Optional[int] = None
    ) -> Tuple[np.ndarray, List[Tuple[List[int], List[float]]]]:
        """Encode course passages into dense vectors and sorted sparse lexical weights.

        Uses model.encode_corpus() natively.

        Returns:
            dense_vectors: np.ndarray of shape (N, 1024)
            sparse_vectors: List of (indices, values) tuples with indices sorted ascending.
        """
        if not texts:
            return np.empty((0, config.DENSE_VECTOR_DIM)), []

        bs = batch_size or self.batch_size
        output = self._model.encode_corpus(
            texts,
            batch_size=bs,
            max_length=config.MAX_INPUT_LENGTH,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False
        )

        dense_vecs = output["dense_vecs"]
        raw_lexical_weights = output["lexical_weights"]

        sorted_sparse: List[Tuple[List[int], List[float]]] = []
        for weights_dict in raw_lexical_weights:
            indices, values = sort_sparse_lexical_weights(weights_dict)
            sorted_sparse.append((indices, values))

        return dense_vecs, sorted_sparse

    def encode_queries(
        self,
        queries: List[str],
        batch_size: Optional[int] = None
    ) -> Tuple[np.ndarray, List[Tuple[List[int], List[float]]]]:
        """Encode standard queries into dense vectors and sorted sparse lexical weights.

        Uses model.encode_queries() natively.

        Returns:
            dense_vectors: np.ndarray of shape (N, 1024)
            sparse_vectors: List of (indices, values) tuples with indices sorted ascending.
        """
        if not queries:
            return np.empty((0, config.DENSE_VECTOR_DIM)), []

        bs = batch_size or self.batch_size
        output = self._model.encode_queries(
            queries,
            batch_size=bs,
            max_length=config.MAX_INPUT_LENGTH,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False
        )

        dense_vecs = output["dense_vecs"]
        raw_lexical_weights = output["lexical_weights"]

        sorted_sparse: List[Tuple[List[int], List[float]]] = []
        for weights_dict in raw_lexical_weights:
            indices, values = sort_sparse_lexical_weights(weights_dict)
            sorted_sparse.append((indices, values))

        return dense_vecs, sorted_sparse

