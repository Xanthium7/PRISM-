"""Deciders sub-package: segmenters, routers, and card writers."""
from .interfaces import CardWriter, Router, SegmentDecision, Segmenter
from .gemini_decider import DecisionError, GeminiDecider
from .llm import GeminiCardWriter, LLMCardWriter, TopicCardOutput
from .search_decider import SearchRouter, SearchSegmenter
from .rag import (
    ChunkResult,
    GoogleProvider,
    L4Config,
    L4Error,
    LocalRAG,
    ProviderError,
    RetrievalError,
    SourceDocumentError,
)

__all__ = [
    "SegmentDecision",
    "Segmenter",
    "Router",
    "CardWriter",
    "SearchSegmenter",
    "SearchRouter",
    "GeminiDecider",
    "DecisionError",
    "LLMCardWriter",
    "GeminiCardWriter",
    "TopicCardOutput",
    "ChunkResult",
    "GoogleProvider",
    "L4Config",
    "L4Error",
    "LocalRAG",
    "ProviderError",
    "RetrievalError",
    "SourceDocumentError",
]
