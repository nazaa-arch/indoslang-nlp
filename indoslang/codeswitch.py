"""Code-switching (ID / EN / SLANG / PROTECTED) tagger and metrics for IndoSlang-NLP."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

# Common English words frequent in Indonesian-English code-switching (social media & commerce)
COMMON_EN_TOKENS: frozenset[str] = frozenset({
    "the", "is", "are", "was", "were", "be", "been", "to", "of", "and", "or", "for",
    "in", "on", "at", "with", "without", "this", "that", "these", "those", "it", "its",
    "you", "your", "me", "my", "we", "our", "they", "their", "so", "very", "really",
    "just", "only", "which", "what", "when", "where", "why", "how", "but", "because",
    "if", "else", "then", "also", "more", "less", "good", "bad", "best", "worst",
    "nice", "cool", "cute", "love", "like", "hate", "want", "need", "know", "think",
    "feel", "make", "take", "give", "keep", "check", "update", "review", "order",
    "buy", "sell", "free", "sale", "deal", "promo", "voucher", "cashback", "bundle",
    "checkout", "live", "host", "link", "bio", "story", "feed", "post", "comment",
    "share", "follow", "subscribe", "content", "creator", "brand", "product", "item",
    "price", "discount", "shipping", "delivery", "stock", "ready", "sold", "out",
    "limited", "exclusive", "premium", "original", "quality", "worth", "literally",
    "actually", "honestly", "basically", "seriously", "finally", "already", "still",
    "maybe", "never", "always", "everyone", "someone", "something", "nothing",
    "anything", "please", "sorry", "thank", "thanks", "welcome", "support", "service",
    "fast", "slow", "response", "recommended", "trusted", "official", "store", "shop",
    "online", "offline", "mindset", "vibes", "toxic", "healing", "burnout", "ghosting",
    "overthinking", "flexing", "cringe", "salty", "valid", "rizz", "slay", "pov",
    "roas", "gmv", "ctr", "cvr", "hook", "script", "campaign", "ads", "traffic",
    "reach", "engagement", "conversion", "growth", "scaling", "funnel", "kpi",
})

_TOKEN_EXTRACT_RE = re.compile(r"<[A-Z0-9_]+>|[A-Za-z0-9'\-]+")


@dataclass
class CodeSwitchToken:
    """Language tag assignment for a single token."""

    token: str
    lang: str  # ID | EN | SLANG | NUM | PROTECTED | OTHER

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class CodeSwitchReport:
    """Summary metrics for Indonesian-English-Slang code-switching."""

    tokens: list[CodeSwitchToken] = field(default_factory=list)
    id_count: int = 0
    en_count: int = 0
    slang_count: int = 0
    protected_count: int = 0
    total_lexical_tokens: int = 0
    id_ratio: float = 0.0
    en_ratio: float = 0.0
    slang_ratio: float = 0.0
    switch_points: int = 0
    code_switch_index: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": [t.to_dict() for t in self.tokens],
            "id_count": self.id_count,
            "en_count": self.en_count,
            "slang_count": self.slang_count,
            "protected_count": self.protected_count,
            "total_lexical_tokens": self.total_lexical_tokens,
            "id_ratio": self.id_ratio,
            "en_ratio": self.en_ratio,
            "slang_ratio": self.slang_ratio,
            "switch_points": self.switch_points,
            "code_switch_index": self.code_switch_index,
        }


class CodeSwitchAnalyzer:
    """Classifies tokens into ID / EN / SLANG / PROTECTED and computes switch metrics."""

    def __init__(
        self,
        id_vocab: set[str] | None = None,
        slang_keys: set[str] | None = None,
        en_vocab: frozenset[str] | set[str] | None = None,
    ) -> None:
        self.id_vocab: set[str] = id_vocab or set()
        self.slang_keys: set[str] = slang_keys or set()
        self.en_vocab: frozenset[str] | set[str] = en_vocab if en_vocab is not None else COMMON_EN_TOKENS

    def classify_token(self, token: str) -> str:
        """Assign a single token tag: PROTECTED, NUM, SLANG, EN, ID, or OTHER."""
        if token.startswith("<") and token.endswith(">"):
            return "PROTECTED"
        low = token.lower()
        if low.isdigit() or re.fullmatch(r"\d+(?:rb|k|jt|x|m|b|cm|ml|kg)", low):
            return "NUM"
        if low in self.slang_keys:
            return "SLANG"
        if low in self.en_vocab:
            return "EN"
        if low in self.id_vocab:
            return "ID"
        # Heuristic: common Indonesian morphological endings
        if len(low) >= 5 and (low.endswith(("nya", "kan", "lah", "kah", "pun")) or low.startswith(("meng", "meny", "peng", "ber", "ter"))):
            return "ID"
        return "OTHER"

    def analyze(self, text: str) -> CodeSwitchReport:
        """Analyze code-switching distribution and switch points in a text."""
        if not text or not text.strip():
            return CodeSwitchReport()

        raw_tokens = _TOKEN_EXTRACT_RE.findall(text)
        tagged: list[CodeSwitchToken] = []
        id_count = 0
        en_count = 0
        slang_count = 0
        protected_count = 0
        lexical_langs: list[str] = []

        for tok in raw_tokens:
            lang = self.classify_token(tok)
            tagged.append(CodeSwitchToken(token=tok, lang=lang))
            if lang == "ID":
                id_count += 1
                lexical_langs.append(lang)
            elif lang == "EN":
                en_count += 1
                lexical_langs.append(lang)
            elif lang == "SLANG":
                slang_count += 1
                lexical_langs.append(lang)
            elif lang == "PROTECTED":
                protected_count += 1

        total_lex = len(lexical_langs)
        if total_lex == 0:
            return CodeSwitchReport(tokens=tagged, protected_count=protected_count)

        switch_points = sum(
            1 for prev, curr in zip(lexical_langs, lexical_langs[1:]) if prev != curr
        )
        max_switches = max(total_lex - 1, 1)
        # Switch index: ratio of language transitions over possible transition slots (0.0-1.0)
        csi = round(switch_points / max_switches, 4) if total_lex > 1 else 0.0

        return CodeSwitchReport(
            tokens=tagged,
            id_count=id_count,
            en_count=en_count,
            slang_count=slang_count,
            protected_count=protected_count,
            total_lexical_tokens=total_lex,
            id_ratio=round(id_count / total_lex, 4),
            en_ratio=round(en_count / total_lex, 4),
            slang_ratio=round(slang_count / total_lex, 4),
            switch_points=switch_points,
            code_switch_index=csi,
        )
