"""IndoSlang-NLP: Fast, deterministic Indonesian slang and informal text normalizer."""

from indoslang.affect import AffectiveFeatures
from indoslang.live_commerce import (
    LiveCommerceExtractor,
    SellingScriptAnalysis,
    SellingSignal,
    TranscriptCleaner,
    TranscriptCleaningStats,
)
from indoslang.normalizer import IndoNormalizer, NormalizedDoc, TraceStep

try:
    from indoslang.sklearn import IndoSlangTransformer
except ImportError:  # scikit-learn is an optional dependency
    IndoSlangTransformer = None  # type: ignore[assignment,misc]

__version__ = "0.2.1"
__all__ = [
    "AffectiveFeatures",
    "IndoNormalizer",
    "IndoSlangTransformer",
    "LiveCommerceExtractor",
    "NormalizedDoc",
    "SellingScriptAnalysis",
    "SellingSignal",
    "TraceStep",
    "TranscriptCleaner",
    "TranscriptCleaningStats",
    "__version__",
]
