"""Immutable configuration and domain presets for IndoSlang-NLP v2+."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from indoslang.exceptions import ConfigurationError

VALID_AMBIGUITY_MODES = ("conservative", "aggressive", "context_aware")
VALID_EMOJI_MODES = ("ignore", "remove", "demojize")


@dataclass(frozen=True)
class NormalizerConfig:
    """Immutable configuration object for `IndoNormalizer`.

    Supports reproducible hashing, JSON/TOML serialization, and domain presets.
    """

    ambiguity_mode: str = "conservative"
    fix_elongation: bool = True
    fix_leetspeak: bool = True
    expand_reduplication: bool = True
    clean_social_tags: bool = True
    mask_pii: bool = True
    emoji: str = "ignore"
    preserve_acronyms: bool = True
    lowercase: bool = True
    translate_indoglish: bool = False
    extract_features: bool = False
    extra_lexicons: tuple[str, ...] = field(default_factory=tuple)
    dict_version: str = "2026.12"
    deduplicate_words: bool = False
    normalize_morphology: bool = False
    custom_lexicon: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    disambiguator: str = "rule"

    def __post_init__(self) -> None:
        if self.ambiguity_mode not in VALID_AMBIGUITY_MODES:
            raise ConfigurationError(
                f"Invalid ambiguity_mode: '{self.ambiguity_mode}'. "
                f"Must be one of {VALID_AMBIGUITY_MODES}."
            )
        if self.emoji not in VALID_EMOJI_MODES:
            raise ConfigurationError(
                f"Invalid emoji mode: '{self.emoji}'. Must be one of {VALID_EMOJI_MODES}."
            )
        if self.disambiguator not in ("rule", "ngram"):
            raise ConfigurationError(
                f"Invalid disambiguator: '{self.disambiguator}'. Must be 'rule' or 'ngram'."
            )

    @property
    def config_hash(self) -> str:
        """Deterministic 8-char SHA-256 fingerprint covering all behavioral options."""
        extra_names = ",".join(sorted(Path(p).name for p in self.extra_lexicons))
        custom_str = ",".join(f"{k}={v}" for k, v in sorted(self.custom_lexicon))
        cfg_str = (
            f"{self.ambiguity_mode}|{self.fix_elongation}|{self.fix_leetspeak}|"
            f"{self.expand_reduplication}|{self.clean_social_tags}|{self.mask_pii}|"
            f"{self.emoji}|{self.preserve_acronyms}|{self.lowercase}|"
            f"{self.translate_indoglish}|{self.extract_features}|{self.deduplicate_words}|"
            f"{self.normalize_morphology}|{self.dict_version}|{extra_names}|{custom_str}|{self.disambiguator}"
        )
        return hashlib.sha256(cfg_str.encode("utf-8")).hexdigest()[:8]

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        data = asdict(self)
        data["extra_lexicons"] = list(self.extra_lexicons)
        data["custom_lexicon"] = dict(self.custom_lexicon)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizerConfig:
        """Construct a `NormalizerConfig` from a dictionary (normalizing nested types)."""
        copied = dict(data)
        if "extra_lexicons" in copied and copied["extra_lexicons"] is not None:
            copied["extra_lexicons"] = tuple(str(p) for p in copied["extra_lexicons"])
        if "custom_lexicon" in copied and isinstance(copied["custom_lexicon"], dict):
            copied["custom_lexicon"] = tuple(
                sorted((str(k), str(v)) for k, v in copied["custom_lexicon"].items())
            )
        return cls(**copied)


PRESETS: dict[str, NormalizerConfig] = {
    "social_media": NormalizerConfig(
        ambiguity_mode="context_aware",
        mask_pii=True,
        extract_features=True,
        deduplicate_words=True,
        emoji="ignore",
    ),
    "live_commerce": NormalizerConfig(
        ambiguity_mode="context_aware",
        mask_pii=False,
        deduplicate_words=True,
        normalize_morphology=True,
        emoji="remove",
    ),
    "sentiment": NormalizerConfig(
        ambiguity_mode="context_aware",
        mask_pii=True,
        extract_features=True,
        emoji="demojize",
        lowercase=True,
    ),
    "llm_clean": NormalizerConfig(
        ambiguity_mode="context_aware",
        mask_pii=True,
        deduplicate_words=True,
        normalize_morphology=True,
        emoji="remove",
        translate_indoglish=False,
    ),
    "strict_baku": NormalizerConfig(
        ambiguity_mode="aggressive",
        mask_pii=True,
        normalize_morphology=True,
        translate_indoglish=True,
        deduplicate_words=True,
        emoji="remove",
    ),
}
