"""Main pipeline orchestrator for IndoSlang-NLP."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from indoslang._version import __version__
from indoslang.affect import AffectiveFeatureExtractor, AffectiveFeatures
from indoslang.cleaner import TextCleaner
from indoslang.codeswitch import CodeSwitchAnalyzer, CodeSwitchReport
from indoslang.config import PRESETS, NormalizerConfig
from indoslang.disambiguator import DisambiguatorBackend
from indoslang.elongation import DeElongator, load_whitelist_elongation
from indoslang.emoji_punct import compress_punctuation, handle_emoji
from indoslang.exceptions import ConfigurationError
from indoslang.leetspeak import LeetspeakDecoder
from indoslang.lexicon import LexiconMatcher
from indoslang.morphology import MorphologyNormalizer
from indoslang.pii import PIIMasker
from indoslang.protect import TokenProtector, load_official_acronyms
from indoslang.reduplication import ReduplicationResolver

logger = logging.getLogger("indoslang")

HookStage = Literal["pre_clean", "pre_lexicon", "post_lexicon", "post_restore"]
HookFn = Callable[[str], str]
_VALID_HOOK_STAGES: frozenset[str] = frozenset({"pre_clean", "pre_lexicon", "post_lexicon", "post_restore"})


@dataclass
class TraceStep:
    """Audit trace step representing an individual transformation with span offsets."""

    stage: str
    original_token: str
    transformed_token: str
    rule_source: str
    start: int = -1
    end: int = -1
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NormalizedDoc:
    """Normalized document container with text, affective features, trace, stats, and metadata."""

    text: str
    features: dict[str, Any]
    trace_steps: list[TraceStep]
    meta: dict[str, Any]
    changed: bool = False
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the normalized document to a plain JSON-safe dictionary."""
        return {
            "text": self.text,
            "features": self.features,
            "trace_steps": [s.to_dict() for s in self.trace_steps],
            "meta": self.meta,
            "changed": self.changed,
            "stats": self.stats,
        }

    def to_json(self, indent: int | None = None) -> str:
        """Serialize the normalized document to a JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def load_vocab_baku(path: str | None = None) -> set[str]:
    """Load standard Indonesian vocabulary from file."""
    if path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base_dir, "data", "vocab", "id_vocab_baku.txt")

    vocab: set[str] = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                w = line.strip().lower()
                if w and not w.startswith("#"):
                    vocab.add(w)
    return vocab


class IndoNormalizer:
    """Indonesian social media and informal text normalizer.

    Provides deterministic, high-throughput text normalization with support for
    de-elongation, leetspeak decoding, reduplication resolution, Aho-Corasick lexicon
    matching, context-aware disambiguation, informal morphology, PII masking,
    affective feature extraction, immutable configs, presets, and pipeline hooks.
    """

    LIB_VERSION = __version__

    def __init__(
        self,
        ambiguity_mode: str = "conservative",
        fix_elongation: bool = True,
        fix_leetspeak: bool = True,
        expand_reduplication: bool = True,
        clean_social_tags: bool = True,
        mask_pii: bool = True,
        emoji: str = "ignore",
        preserve_acronyms: bool = True,
        lowercase: bool = True,
        translate_indoglish: bool = False,
        extract_features: bool = False,
        extra_lexicons: list[str | Path] | None = None,
        dict_version: str = "2026.12",
        deduplicate_words: bool = False,
        normalize_morphology: bool = False,
        config: NormalizerConfig | None = None,
        custom_lexicon: dict[str, str] | None = None,
        disambiguator: str | DisambiguatorBackend | None = None,
    ) -> None:
        if config is not None:
            resolved_cfg = config
        else:
            extra_tuple = tuple(str(p) for p in (extra_lexicons or []))
            custom_tuple = tuple(sorted((str(k), str(v)) for k, v in (custom_lexicon or {}).items()))
            disamb_cfg = disambiguator if isinstance(disambiguator, str) else "rule"
            resolved_cfg = NormalizerConfig(
                ambiguity_mode=ambiguity_mode,
                fix_elongation=fix_elongation,
                fix_leetspeak=fix_leetspeak,
                expand_reduplication=expand_reduplication,
                clean_social_tags=clean_social_tags,
                mask_pii=mask_pii,
                emoji=emoji,
                preserve_acronyms=preserve_acronyms,
                lowercase=lowercase,
                translate_indoglish=translate_indoglish,
                extract_features=extract_features,
                extra_lexicons=extra_tuple,
                dict_version=dict_version,
                deduplicate_words=deduplicate_words,
                normalize_morphology=normalize_morphology,
                custom_lexicon=custom_tuple,
                disambiguator=disamb_cfg,
            )

        self.config: NormalizerConfig = resolved_cfg
        self.ambiguity_mode = resolved_cfg.ambiguity_mode
        self.fix_elongation = resolved_cfg.fix_elongation
        self.fix_leetspeak = resolved_cfg.fix_leetspeak
        self.expand_reduplication = resolved_cfg.expand_reduplication
        self.clean_social_tags = resolved_cfg.clean_social_tags
        self.mask_pii = resolved_cfg.mask_pii
        self.emoji = resolved_cfg.emoji
        self.preserve_acronyms = resolved_cfg.preserve_acronyms
        self.lowercase = resolved_cfg.lowercase
        self.translate_indoglish = resolved_cfg.translate_indoglish
        self.extract_features = resolved_cfg.extract_features
        self.extra_lexicons: list[str | Path] = list(resolved_cfg.extra_lexicons)
        self.dict_version = resolved_cfg.dict_version
        self.deduplicate_words = resolved_cfg.deduplicate_words
        self.normalize_morphology = resolved_cfg.normalize_morphology
        self.custom_lexicon: dict[str, str] = dict(resolved_cfg.custom_lexicon)
        resolved_disamb: str | DisambiguatorBackend = (
            disambiguator if disambiguator is not None and not isinstance(disambiguator, str) else resolved_cfg.disambiguator
        )
        self.disambiguator_name: str = (
            resolved_disamb if isinstance(resolved_disamb, str) else type(resolved_disamb).__name__
        )
        self.config_hash = resolved_cfg.config_hash

        # Pipeline hooks (v2.0.0)
        self._hooks: dict[str, list[HookFn]] = {s: [] for s in _VALID_HOOK_STAGES}

        # 1. Vocab and Whitelists
        self.vocab = load_vocab_baku()
        self.whitelist_elongation = load_whitelist_elongation()
        self.official_acronyms = load_official_acronyms()

        # 2. Pipeline Sub-engines
        self.cleaner = TextCleaner(clean_social_tags=self.clean_social_tags)
        self.pii_masker = PIIMasker(
            mask_phone=self.mask_pii,
            mask_email=self.mask_pii,
            mask_user=self.mask_pii,
            mask_id=self.mask_pii,
            mask_account=self.mask_pii,
        )
        self.token_protector = TokenProtector(
            official_acronyms=self.official_acronyms,
            preserve_acronyms=self.preserve_acronyms,
        )
        # 3. Lexicon Matcher (Aho-Corasick)
        self.lexicon_matcher = LexiconMatcher(
            ambiguity_mode=self.ambiguity_mode,
            translate_indoglish=self.translate_indoglish,
            extra_lexicons=self.extra_lexicons,
            custom_lexicon=self.custom_lexicon,
            disambiguator=resolved_disamb,
        )

        slang_keys = set(self.lexicon_matcher.entries.keys())
        base_map = {k: e.normalized for k, e in self.lexicon_matcher.entries.items() if not e.is_multiword}
        self.reduplication_resolver = ReduplicationResolver(base_map=base_map)

        # 4. Leetspeak & Elongation Engines
        self.leetspeak_decoder = LeetspeakDecoder(
            vocab=self.vocab,
            slang_keys=slang_keys,
        )
        self.de_elongator = DeElongator(
            vocab=self.vocab,
            whitelist=self.whitelist_elongation,
            slang_keys=slang_keys,
        )

        # 5. Morphology Normalizer & Code-Switching Analyzer
        self.morphology_normalizer = MorphologyNormalizer(vocab=self.vocab)
        self.code_switch_analyzer = CodeSwitchAnalyzer(
            id_vocab=self.vocab,
            slang_keys=slang_keys,
        )

    def register_hook(self, stage: HookStage, fn: HookFn) -> IndoNormalizer:
        """Register a custom text transformation hook at a named pipeline stage.

        Returns `self` for fluent chaining.
        """
        if stage not in _VALID_HOOK_STAGES:
            raise ConfigurationError(
                f"Invalid hook stage: '{stage}'. Must be one of {sorted(_VALID_HOOK_STAGES)}."
            )
        self._hooks[stage].append(fn)
        return self

    def _run_hooks(self, stage: str, text: str) -> str:
        for fn in self._hooks[stage]:
            text = fn(text)
        return text

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> IndoNormalizer:
        """Instantiate `IndoNormalizer` from a built-in domain preset with optional overrides."""
        if name not in PRESETS:
            raise ConfigurationError(
                f"Unknown preset: '{name}'. Available presets: {sorted(PRESETS.keys())}"
            )
        base = PRESETS[name].to_dict()
        base.update(overrides)
        return cls(config=NormalizerConfig.from_dict(base))

    def normalize(self, text: Any) -> str:
        """Normalize raw informal Indonesian text to standard clean text.

        Contract: Always returns str.
        """
        doc = self.process(text, trace=False)
        return doc.text

    def process(self, text: Any, trace: bool = False) -> NormalizedDoc:
        """Process text through the pipeline and return NormalizedDoc."""
        trace_steps: list[TraceStep] = []

        # 0. Non-string safety & check
        sanitized = self.cleaner.sanitize_input(text)
        if not sanitized.strip():
            features = AffectiveFeatures().to_dict() if self.extract_features else {}
            meta = {
                "lib_version": self.LIB_VERSION,
                "dict_version": self.dict_version,
                "config_hash": self.config_hash,
            }
            return NormalizedDoc(
                text="",
                features=features,
                trace_steps=trace_steps,
                meta=meta,
                changed=False,
                stats={"raw_chars": 0, "normalized_chars": 0, "reduction_steps": 0},
            )

        raw_chars = len(sanitized)

        # Hook: pre_clean
        current_text = self._run_hooks("pre_clean", sanitized)

        # Stage 1: Sanitasi & PII Masking
        current_text = self.cleaner.clean(current_text)
        if self.mask_pii:
            current_text = self.pii_masker.mask(current_text)

        # Stage 2: Proteksi Token
        current_text, protected_map = self.token_protector.protect(current_text)

        # Stage 3: Ekstraktor Sinyal Afektif (pre-casefold & pre-compression)
        affect_features = None
        if self.extract_features:
            affect_features = AffectiveFeatureExtractor.extract_pre_normalization(current_text)

        # Stage 4: Normalisasi Bentuk Huruf (Case folding)
        if self.lowercase:
            current_text = current_text.lower()

        # Stage 5: Dekoder Leetspeak & Algospeak
        if self.fix_leetspeak:
            orig_before_leet = current_text
            current_text = self.leetspeak_decoder.decode_text(current_text)
            if trace and current_text != orig_before_leet:
                trace_steps.append(TraceStep(
                    stage="leetspeak",
                    original_token=orig_before_leet,
                    transformed_token=current_text,
                    rule_source="leetspeak_map",
                ))

        # Stage 6: De-elongation Adaptif
        if self.fix_elongation:
            current_text, elongated_tokens = self.de_elongator.process_text(current_text)
            if affect_features is not None:
                affect_features.elongation_count = len(elongated_tokens)
                affect_features.elongated_tokens = elongated_tokens

        # Stage 7: Resolusi Reduplikasi & Klitik
        if self.expand_reduplication:
            orig_before_redup = current_text
            current_text = self.reduplication_resolver.expand(current_text)
            if trace and current_text != orig_before_redup:
                trace_steps.append(TraceStep(
                    stage="reduplication",
                    original_token=orig_before_redup,
                    transformed_token=current_text,
                    rule_source="reduplication_clitic_rule",
                ))

        # Hook: pre_lexicon
        current_text = self._run_hooks("pre_lexicon", current_text)

        # Stage 8: Pencocokan Leksikon Aho-Corasick
        trace_lexicon: list[dict[str, Any]] | None = [] if trace else None
        current_text = self.lexicon_matcher.replace(current_text, trace_records=trace_lexicon)
        if trace and trace_lexicon:
            for item in trace_lexicon:
                trace_steps.append(TraceStep(
                    stage=str(item["stage"]),
                    original_token=str(item["original_token"]),
                    transformed_token=str(item["transformed_token"]),
                    rule_source=str(item["rule_source"]),
                    start=int(item.get("start", -1)),
                    end=int(item.get("end", -1)),
                    confidence=float(item.get("confidence", 1.0)),
                ))

        # Hook: post_lexicon
        current_text = self._run_hooks("post_lexicon", current_text)

        # Stage 8.5: Optional informal Indonesian morphology normalization (-in / nge-)
        if self.normalize_morphology:
            trace_morph: list[dict[str, str]] | None = [] if trace else None
            current_text = self.morphology_normalizer.normalize_text(current_text, trace_records=trace_morph)
            if trace and trace_morph:
                for item_m in trace_morph:
                    trace_steps.append(TraceStep(
                        stage=item_m["stage"],
                        original_token=item_m["original_token"],
                        transformed_token=item_m["transformed_token"],
                        rule_source=item_m["rule_source"],
                    ))

        # Stage 8.6: Optional consecutive duplicate word collapse
        if self.deduplicate_words:
            orig_before_dedup = current_text
            current_text = re.sub(
                r"\b([a-zA-Z]{2,})(?:\s+\1)+\b",
                r"\1",
                current_text,
                flags=re.IGNORECASE,
            )
            if trace and current_text != orig_before_dedup:
                trace_steps.append(TraceStep(
                    stage="deduplicate",
                    original_token=orig_before_dedup,
                    transformed_token=current_text,
                    rule_source="consecutive_duplicate_collapse",
                ))

        # Stage 9: Emoji & Pungtuasi
        current_text = handle_emoji(current_text, mode=self.emoji)
        punct_repeats = 2 if self.extract_features else 1
        current_text = compress_punctuation(current_text, max_repeats=punct_repeats)

        # Stage 10: Post-Processing & Restore Protected Tokens
        current_text = TokenProtector.restore(current_text, protected_map)
        current_text = self._run_hooks("post_restore", current_text)
        current_text = re.sub(r" +", " ", current_text).strip()

        if affect_features is not None:
            affect_features = AffectiveFeatureExtractor.extract_post_normalization(
                current_text,
                affect_features,
            )

        features_dict = affect_features.to_dict() if affect_features is not None else {}
        meta = {
            "lib_version": self.LIB_VERSION,
            "dict_version": self.dict_version,
            "config_hash": self.config_hash,
        }
        stats = {
            "raw_chars": raw_chars,
            "normalized_chars": len(current_text),
            "reduction_steps": len(trace_steps),
        }

        return NormalizedDoc(
            text=current_text,
            features=features_dict,
            trace_steps=trace_steps,
            meta=meta,
            changed=current_text != sanitized.strip(),
            stats=stats,
        )

    def transform_batch(
        self,
        texts: list[Any],
        n_jobs: int = 1,
        batch_size: int = 1000,
    ) -> list[str]:
        """Normalize a collection of texts efficiently."""
        if not texts:
            return []

        if n_jobs == 1 or len(texts) < 500:
            return [self.normalize(t) for t in texts]

        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        max_workers = min(n_jobs if n_jobs > 0 else multiprocessing.cpu_count(), multiprocessing.cpu_count())
        chunks = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
        results: list[str] = []

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            chunk_results = executor.map(_batch_worker_task, [(chunk, self) for chunk in chunks])
            for sublist in chunk_results:
                results.extend(sublist)

        return results

    def analyze_code_switching(self, text: Any) -> CodeSwitchReport:
        """Analyze ID/EN/SLANG code-switching ratios and switch points for text."""
        sanitized = self.cleaner.sanitize_input(text)
        if not sanitized.strip():
            return CodeSwitchReport()
        return self.code_switch_analyzer.analyze(sanitized)

    def transform_stream(self, texts: Iterable[Any]) -> Iterator[str]:
        """Yield normalized strings lazily for memory-efficient streaming pipelines."""
        for text in texts:
            yield self.normalize(text)

    def process_stream(self, texts: Iterable[Any], trace: bool = False) -> Iterator[NormalizedDoc]:
        """Yield NormalizedDoc objects lazily for streaming pipelines."""
        for text in texts:
            yield self.process(text, trace=trace)

    @classmethod
    def from_config(cls, config_path: str | Path) -> IndoNormalizer:
        """Create an IndoNormalizer instance from a TOML or JSON config file."""
        config_path = Path(config_path)
        if not config_path.exists():
            raise ConfigurationError(f"Config file not found: {config_path}")

        content = config_path.read_text(encoding="utf-8")
        if config_path.suffix.lower() == ".json":
            cfg = json.loads(content)
        elif config_path.suffix.lower() == ".toml":
            try:
                import tomllib
                cfg = tomllib.loads(content)
            except ImportError:
                import toml
                cfg = toml.loads(content)
        else:
            raise ConfigurationError(f"Unsupported config format: {config_path.suffix}")

        return cls(config=NormalizerConfig.from_dict(cfg))


def _batch_worker_task(args: tuple[list[Any], IndoNormalizer]) -> list[str]:
    """Top-level helper function for multiprocessing batch execution."""
    chunk, normalizer = args
    return [normalizer.normalize(t) for t in chunk]
