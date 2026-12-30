"""Deciders sub-package: segmenters, routers, and card writers."""
from .keywords import KeywordCardWriter, KeywordRouter, KeywordSegmenter
from .interfaces import CardWriter, Router, SegmentDecision, Segmenter
from .gemini_decider import DecisionError, GeminiDecider
from .laya_decider import (
    LayaRouter,
    LayaSegmenter,
    format_topic_card,
    get_shared_router,
    reset_shared_router,
)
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
    "LayaSegmenter",
    "LayaRouter",
    "format_topic_card",
    "get_shared_router",
    "reset_shared_router",
    "LLMCardWriter",
    "GeminiCardWriter",
    "TopicCardOutput",
    "KeywordSegmenter",
    "KeywordRouter",
    "KeywordCardWriter",
    "ChunkResult",
    "GoogleProvider",
    "L4Config",
    "L4Error",
    "LocalRAG",
    "ProviderError",
    "RetrievalError",
    "SourceDocumentError",
]
