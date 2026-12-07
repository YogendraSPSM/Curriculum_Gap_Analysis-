"""Atlas Project 8 - RAG Pipeline Module."""

from rag.document_utils import extract_document_content, ScannedDocumentException
from rag.standards_parser import parse_standards_file, StandardRecord
from rag.chunker import CourseChunker, CourseChunk
from rag.bedrock_embeddings import BedrockEmbeddingProvider
from rag.embeddings import get_embedding_engine
from rag.indexer import CourseIndexer
from rag.retriever import AtlasCourseRetriever
from rag.rag_pipeline import AtlasRAGPipeline

__all__ = [
    "extract_document_content",
    "ScannedDocumentException",
    "parse_standards_file",
    "StandardRecord",
    "CourseChunker",
    "CourseChunk",
    "BedrockEmbeddingProvider",
    "get_embedding_engine",
    "CourseIndexer",
    "AtlasCourseRetriever",
    "AtlasRAGPipeline",
]

