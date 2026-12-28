"""IndoSlang-NLP: Fast, deterministic Indonesian slang and informal text normalizer."""

from indoslang._version import __version__
from indoslang.affect import AffectiveFeatures
from indoslang.asr_corrector import (
    ASRCorrectionResult,
    ASRCorrectionTrace,
    IndonesianLiveASRCorrector,
    compute_cer,
    compute_wer,
    indo_phonetic_key,
)
from indoslang.codeswitch import CodeSwitchAnalyzer, CodeSwitchReport, CodeSwitchToken
from indoslang.config import PRESETS, NormalizerConfig
from indoslang.disambiguator import (
    DisambiguatorBackend,
    RuleContextDisambiguator,
    StatisticalNgramDisambiguator,
)
from indoslang.live_commerce import (
    LiveCommerceExtractor,
    SellingScriptAnalysis,
    SellingSignal,
    TranscriptCleaner,
    TranscriptCleaningStats,
)
from indoslang.morphology import MorphologyNormalizer
from indoslang.normalizer import IndoNormalizer, NormalizedDoc, TraceStep
from indoslang.pipeline import BatchReport, IndoPipeline

try:
    from indoslang.sklearn import IndoSlangTransformer
except ImportError:  # scikit-learn is an optional dependency
    IndoSlangTransformer = None  # type: ignore[assignment,misc]

__all__ = [
    "ASRCorrectionResult",
    "ASRCorrectionTrace",
    "AffectiveFeatures",
    "BatchReport",
    "CodeSwitchAnalyzer",
    "CodeSwitchReport",
    "CodeSwitchToken",
    "DisambiguatorBackend",
    "IndoNormalizer",
    "IndoPipeline",
    "IndoSlangTransformer",
    "IndonesianLiveASRCorrector",
    "LiveCommerceExtractor",
    "MorphologyNormalizer",
    "NormalizedDoc",
    "NormalizerConfig",
    "PRESETS",
    "RuleContextDisambiguator",
    "SellingScriptAnalysis",
    "SellingSignal",
    "StatisticalNgramDisambiguator",
    "TraceStep",
    "TranscriptCleaner",
    "TranscriptCleaningStats",
    "__version__",
    "compute_cer",
    "compute_wer",
    "indo_phonetic_key",
]
