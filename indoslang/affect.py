"""Affective signal preservation and feature extraction for IndoSlang-NLP.

Preserves emotion markers (yelling caps ratio, exclamations, questions,
positive/negative emoticons, laughter markers, negation scope, intensifiers,
sarcasm cues, and word elongation) for downstream sentiment analysis.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

# Negative emojis and emoticons indicating sadness, frustration, or anger
NEGATIVE_EMOJIS_AND_EMOTICONS: set[str] = {
    "😭", "😡", "🤬", "😢", "😠", "👿", "💔", "😞", "😔", "😣", "😫", "😩",
    "🥺", "😤", "😿", "😾",
    ":(", ":-(", ":'(", ":'-(", "D:", "D=", "Dx",
}

# Positive emojis and emoticons indicating happiness, praise, or approval
POSITIVE_EMOJIS_AND_EMOTICONS: set[str] = {
    "😍", "😊", "😄", "😁", "🥰", "😂", "🤣", "👍", "❤️", "❤", "🔥", "✨",
    "🎉", "💯", "🥳", "🤩", "👏", "🙏",
    ":)", ":-)", ":D", ":-D", "^^",
}

_LAUGHTER_PATTERN = re.compile(
    r"\b(?:wk(?:wk)+w?|ha(?:ha)+h?|he(?:he)+h?|hi(?:hi)+h?|xi(?:xi)+|awok(?:wok|w)+|ngakak)\b",
    re.IGNORECASE,
)

_NEGATION_WORDS: frozenset[str] = frozenset({
    "tidak", "bukan", "belum", "jangan", "kurang", "tanpa",
    "gak", "ga", "gk", "nggak", "ngga", "enggak", "kagak", "ndak", "ora",
})

_INTENSIFIER_WORDS: frozenset[str] = frozenset({
    "sangat", "banget", "sekali", "parah", "super", "paling", "amat",
    "bgt", "poll", "habis", "abis", "benar-benar",
})

_POSITIVE_PRAISE_WORDS: frozenset[str] = frozenset({
    "bagus", "mantap", "keren", "hebat", "luar", "puas", "ramah", "cepat",
    "terbaik", "sempurna", "juara", "recommended", "rekomen", "rekomendasi",
})

_NEGATIVE_CUE_WORDS: frozenset[str] = frozenset({
    "kecewa", "parah", "lambat", "rusak", "buruk", "jelek", "penipu", "tipu",
    "rugi", "boncos", "zonk", "komplain", "benci", "nyesel", "menyesal",
})

_TOKEN_RE = re.compile(r"[a-zA-Z0-9'\-]+")


@dataclass
class AffectiveFeatures:
    """Extracted affective signals for sentiment/emotion modeling."""
    caps_ratio: float = 0.0
    exclamation_count: int = 0
    question_count: int = 0
    emoticon_negative_count: int = 0
    emoticon_positive_count: int = 0
    laughter_count: int = 0
    negation_count: int = 0
    negated_spans: list[str] = field(default_factory=list)
    intensifier_count: int = 0
    sarcasm_score: float = 0.0
    elongation_count: int = 0
    elongated_tokens: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert features to a dictionary."""
        return asdict(self)


class AffectiveFeatureExtractor:
    """Extracts affective and emotional signals from text."""

    @staticmethod
    def extract_pre_normalization(text: str) -> AffectiveFeatures:
        """Extract features that must be measured before lowercasing and punctuation compression."""
        # 1. Punctuation counts
        exclamation_count = text.count("!")
        question_count = text.count("?")

        # 2. Negative & positive emoticons / emojis count
        emoticon_negative_count = sum(text.count(item) for item in NEGATIVE_EMOJIS_AND_EMOTICONS)
        emoticon_positive_count = sum(text.count(item) for item in POSITIVE_EMOJIS_AND_EMOTICONS)

        # 3. Indonesian laughter markers (wkwk, haha, awokwok, ngakak)
        laughter_count = len(_LAUGHTER_PATTERN.findall(text))

        # 4. Caps ratio: uppercase letters / total alphabetic characters
        # Filter out system placeholders (<USER>, <PHONE>, etc.) and protection sentinels (\x02p_0\x03)
        clean_text_for_caps = re.sub(r"<[A-Z0-9_]+>|\x02p_\d+\x03", "", text, flags=re.IGNORECASE)
        letters = [ch for ch in clean_text_for_caps if ch.isalpha()]
        if letters:
            upper_letters = [ch for ch in letters if ch.isupper()]
            caps_ratio = round(len(upper_letters) / len(letters), 4)
        else:
            caps_ratio = 0.0

        return AffectiveFeatures(
            caps_ratio=caps_ratio,
            exclamation_count=exclamation_count,
            question_count=question_count,
            emoticon_negative_count=emoticon_negative_count,
            emoticon_positive_count=emoticon_positive_count,
            laughter_count=laughter_count,
            elongation_count=0,
            elongated_tokens=[],
        )

    @staticmethod
    def extract_post_normalization(normalized_text: str, features: AffectiveFeatures) -> AffectiveFeatures:
        """Enrich AffectiveFeatures with negation scope, intensifiers, and sarcasm heuristics."""
        if not normalized_text:
            return features

        tokens = [t.lower() for t in _TOKEN_RE.findall(normalized_text)]
        negated_spans: list[str] = []
        negation_count = 0
        intensifier_count = 0
        praise_hits = 0
        negative_hits = 0

        for idx, tok in enumerate(tokens):
            if tok in _NEGATION_WORDS:
                negation_count += 1
                span_tokens = tokens[idx : idx + 3]
                if len(span_tokens) >= 2:
                    negated_spans.append(" ".join(span_tokens))
            if tok in _INTENSIFIER_WORDS:
                intensifier_count += 1
            if tok in _POSITIVE_PRAISE_WORDS:
                praise_hits += 1
            if tok in _NEGATIVE_CUE_WORDS:
                negative_hits += 1

        # Sarcasm heuristic (0.0 - 1.0): contradictory sentiment cues
        sarcasm = 0.0
        if praise_hits > 0 and features.emoticon_negative_count > 0:
            sarcasm += 0.55
        if praise_hits > 0 and negative_hits > 0:
            sarcasm += 0.25
        if re.search(r'["\'](?:bagus|mantap|keren|cepat|ramah|puas)["\']', normalized_text, re.IGNORECASE):
            sarcasm += 0.35
        if re.search(r"\b(?:banget|sekali)\s+sih\b", normalized_text, re.IGNORECASE) and (
            "..." in normalized_text or features.emoticon_negative_count > 0 or features.laughter_count > 0
        ):
            sarcasm += 0.30
        if features.emoticon_positive_count > 0 and features.emoticon_negative_count > 0:
            sarcasm += 0.20

        features.negation_count = negation_count
        features.negated_spans = negated_spans
        features.intensifier_count = intensifier_count
        features.sarcasm_score = round(min(sarcasm, 1.0), 4)
        return features
