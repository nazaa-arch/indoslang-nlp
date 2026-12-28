"""Live-Commerce Selling Script & Signal Extractor and Transcript Cleaner.

Provides deterministic, regex + lexicon-backed extraction of Indonesian live-commerce
selling signals (product benefits/manfaat, promo/discount/voucher mentions, CTA phrases,
urgency cues, and brand/product mentions) alongside a batch/streaming ASR transcript
cleaner with token-savings estimation for Studio AI and LLM pipelines.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

from indoslang.asr_corrector import (
    ASRCorrectionResult as ASRCorrectionResult,
    ASRCorrectionTrace as ASRCorrectionTrace,
    IndonesianLiveASRCorrector,
    compute_cer as compute_cer,
    compute_wer as compute_wer,
    indo_phonetic_key as indo_phonetic_key,
)
from indoslang.normalizer import IndoNormalizer


@dataclass
class SellingSignal:
    """A single detected selling signal inside a live-commerce script or transcript."""

    category: str  # benefit | promo | cta | urgency | brand_mention
    phrase: str
    start: int
    end: int
    confidence: float = 0.95
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SellingScriptAnalysis:
    """Structured analysis of an Indonesian live-commerce selling script."""

    raw_text: str
    normalized_text: str
    benefits: list[str]
    promos: list[str]
    ctas: list[str]
    urgency_cues: list[str]
    brand_mentions: list[str]
    signals: list[SellingSignal]
    cta_density: float
    has_promo: bool
    has_urgency: bool
    script_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "benefits": self.benefits,
            "promos": self.promos,
            "ctas": self.ctas,
            "urgency_cues": self.urgency_cues,
            "brand_mentions": self.brand_mentions,
            "signals": [s.to_dict() for s in self.signals],
            "cta_density": self.cta_density,
            "has_promo": self.has_promo,
            "has_urgency": self.has_urgency,
            "script_score": self.script_score,
        }


@dataclass
class TranscriptCleaningStats:
    """Summary metrics for cleaned live-commerce / Studio AI transcripts."""

    segments_processed: int
    segments_kept: int
    raw_chars: int
    cleaned_chars: int
    raw_tokens: int
    cleaned_tokens: int
    tokens_saved: int
    token_savings_pct: float
    chars_saved_pct: float
    filler_removals: int
    duplicate_segments_removed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Pre-compiled Indonesian live-commerce selling signal patterns
_BENEFIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:manfaat(?:nya)?|keunggulan(?:nya)?|kelebihan(?:nya)?|fungsi(?:nya)?)"
        r"(?:\s+[a-z0-9-]+){0,6}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:bikin|membuat|membantu)\s+(?:kulit|wajah|rambut|badan|rumah|dapur|kerja)"
        r"(?:\s+[a-z0-9-]+){1,4}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:mencerahkan|melembapkan|melembabkan|menghaluskan|menyamarkan|melindungi|"
        r"tahan\s+lama|anti\s+lengket|anti\s+air|waterproof|ringan\s+di\s+kulit|"
        r"tidak\s+lengket|cepat\s+meresap|hemat\s+listrik|aman\s+untuk\s+(?:bumil|busui|kulit\s+sensitif)|"
        r"sudah\s+bpom|terdaftar\s+bpom|bersertifikat\s+halal|halal\s+mui|"
        r"bergaransi\s+resmi|garansi\s+\d+\s*(?:bulan|tahun)|original\s+100%|100%\s+original)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:cocok\s+untuk\s+(?:semua\s+jenis\s+kulit|kulit\s+berminyak|kulit\s+kering|pemula|harian))\b",
        re.IGNORECASE,
    ),
)

_PROMO_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:diskon|potongan(?:\s+harga)?|cashback|hemat)\s*(?:up\s+to\s+|hingga\s+|sampai\s+)?"
        r"(?:\d{1,3}\s*%|(?:rp\.?\s*)?\d+(?:[.,]\d+)?\s*(?:rb|ribu|k|jt)?\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:flash\s*sale|harga\s+promo|harga\s+coret|harga\s+spesial|promo\s+live|"
        r"spesial\s+live|tebus\s+murah|beli\s+satu\s+gratis\s+satu|buy\s+1\s+get\s+1|"
        r"bundling(?:\s+hemat)?|paket\s+hemat|gratis\s+ongkos\s+kirim|gratis\s+ongkir|"
        r"free\s+ongkir|voucher(?:\s+(?:toko|live|tambahan|diskon))?|kupon\s+diskon|"
        r"bayar\s+di\s+tempat|cod\s+tersedia)\b",
        re.IGNORECASE,
    ),
)

_CTA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:checkout\s+sekarang|langsung\s+checkout|wajib\s+checkout|pasti\s+checkout|"
        r"gerak\s+cepat\s+checkout|klik\s+keranjang\s+(?:kuning|belanja|oren)|"
        r"cek\s+keranjang\s+(?:kuning|belanja|oren)|"
        r"cek\s+etalase(?:\s+(?:nomor\s+)?\d+)?|klik\s+etalase(?:\s+(?:nomor\s+)?\d+)?|"
        r"amankan\s+stok(?:nya)?|klaim\s+voucher(?:nya)?|langsung\s+pembayaran|"
        r"buruan\s+(?:order|pesan|checkout|beli)|yuk\s+(?:order|checkout|beli)|"
        r"ketik\s+mau|komen\s+mau|tap\s+tap\s+layar|follow\s+(?:dulu|akun|toko))\b",
        re.IGNORECASE,
    ),
)

_URGENCY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:stok\s+(?:terbatas|menipis|hampir\s+habis|tinggal\s+\d+(?:\s*(?:pcs|buah|paket))?)|"
        r"tinggal\s+\d+\s*(?:pcs|buah|paket|slot|menit|detik)|"
        r"sisa\s+(?:sedikit|\d+\s*(?:pcs|buah|paket)?)|"
        r"sebentar\s+lagi\s+(?:habis|naik|tutup)|bentar\s+lagi\s+(?:habis|naik)|"
        r"jangan\s+sampai\s+kehabisan|siapa\s+cepat\s+dia\s+dapat|"
        r"cuma\s+di\s+live\s+ini|hanya\s+(?:di\s+live\s+ini|hari\s+ini|malam\s+ini)|"
        r"terakhir\s+(?:hari\s+ini|malam\s+ini)|hitungan\s+\d+\s+detik|"
        r"gerak\s+cepat|cepat\s+habis|harga\s+segera\s+normal)\b",
        re.IGNORECASE,
    ),
)

_ETALASE_REF_PATTERN = re.compile(
    r"\b(?:etalase|produk|nomor|no\.?)\s*(?:#?\d+)\b",
    re.IGNORECASE,
)

# Transcript noise & ASR cleanup patterns
_TIMESTAMP_PATTERN = re.compile(
    r"(?:\[\s*\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\s*\]|\b\d{1,2}:\d{2}(?::\d{2})?\s*[-–—]\s*)"
)
_SPEAKER_PREFIX_PATTERN = re.compile(
    r"^\s*(?:host|co-host|speaker\s*\d*|pembawa\s+acara|admin)\s*:\s*",
    re.IGNORECASE,
)
_FILLER_PATTERN = re.compile(
    r"\b(?:e{2,}|e+h+|e+m+|e+r+|u+m+|u+h+|h+m+|a+n+u+|y+a+k+|o+k+e+y?\s+g+u+y+s+)\b",
    re.IGNORECASE,
)
_STUTTER_PATTERN = re.compile(r"\b([a-zA-Z]{2,})(?:\s+\1){2,}\b", re.IGNORECASE)

# Whisper / ASR hallucination & live-commerce phonetic artifact patterns
_ASR_HALLUCINATION_PATTERN = re.compile(
    r"(?:terima\s+kasih\s+(?:telah|sudah)\s+menonton|jangan\s+lupa\s+(?:like|subscribe|komen)|"
    r"subtitles?\s+by|amara\.org|selamat\s+menonton|sampai\s+jumpa\s+di\s+video|"
    r"thank\s+you\s+for\s+watching)",
    re.IGNORECASE,
)

_ASR_KEEP_UPPER = frozenset({"COD", "BPOM", "MUI", "WIB", "WITA", "WIT", "SKU", "LIVE", "OBS", "AI"})
_ALL_CAPS_RUN_PATTERN = re.compile(r"\b(?:[A-Z]{4,}\s+){2,}[A-Z]{4,}\b")

_ASR_PHONETIC_FIXES: tuple[tuple[re.Pattern[str], Any], ...] = (
    (re.compile(r"\bkali\s+anteng(?:gal|\s+ini)?\b", re.IGNORECASE), "kalian tinggal"),
    (re.compile(r"\btingle\b", re.IGNORECASE), "tinggal"),
    (re.compile(r"\b(?:tercapin|gercapin)\b", re.IGNORECASE), "gercepin"),
    (re.compile(r"\bgercap\b", re.IGNORECASE), "gercep"),
    (re.compile(r"\b(?:paymentay\s+menin|pemenay\s+manin|pemen\s+menin|payment\s+menin)\b", re.IGNORECASE), "payment-payment-in"),
    (re.compile(r"\b(?:tunggula\s+malama|tunggulah\s+malama|tunggu\s+lamalama)\b", re.IGNORECASE), "tunggu lama-lama"),
    (re.compile(r"\b(?:flechial|flesel|flesh\s*sale|flashel|flash\s*sel)(nya)?\b", re.IGNORECASE), lambda m: "flash sale" + (m.group(1) or "")),
    (re.compile(r"\b(?:cekot|cek\s+out|ceko|check\s+out)\b", re.IGNORECASE), "checkout"),
    (re.compile(r"\betalasi\b", re.IGNORECASE), "etalase"),
    (re.compile(r"\bkerajang\b", re.IGNORECASE), "keranjang"),
    (re.compile(r"\b(?:vaucer|vocer|faucer)\b", re.IGNORECASE), "voucher"),
    (re.compile(r"\b(?:onti|aunti)(?:\s*-\s*(?:onti|aunti))?\b", re.IGNORECASE), lambda m: "aunty-aunty" if "-" in m.group(0) else "aunty"),
    (re.compile(r"\b[uUeE]-(?=[a-zA-Z]{3,})"), ""),
    (re.compile(r"\bbole-bole\b", re.IGNORECASE), "boleh-boleh"),
    (re.compile(r"\bturun\s+turun(?:\s+turunin|in)\b", re.IGNORECASE), "turun-turunin"),
)


def _normalize_caps_run(match: re.Match[str]) -> str:
    words = match.group(0).split()
    return " ".join(w if w in _ASR_KEEP_UPPER else w.lower() for w in words)


def fix_asr_phonetic_artifacts(
    text: str, known_brands: Iterable[str] | None = None
) -> str:
    """Fix common Indonesian Whisper/ASR phonetic garbles, hallucinations, and ALL-CAPS runs."""
    if not text:
        return ""
    return IndonesianLiveASRCorrector(known_brands=known_brands).correct(text).corrected_text


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def _protect_brands(
    text: str, brand_patterns: list[tuple[str, re.Pattern[str]]]
) -> tuple[str, list[tuple[str, str]]]:
    """Replace known brand phrases with placeholders before slang normalization."""
    if not brand_patterns or not text:
        return text, []
    protected = text
    replacements: list[tuple[str, str]] = []
    idx = 0
    for _canonical, pat in brand_patterns:
        def _sub(match: re.Match[str]) -> str:
            nonlocal idx
            token = f"__INDOB_{idx}__"
            idx += 1
            replacements.append((token, match.group(0)))
            return token

        protected = pat.sub(_sub, protected)
    return protected, replacements


def _restore_brands(text: str, replacements: list[tuple[str, str]]) -> str:
    """Restore protected brand placeholders (case-insensitively) after normalization."""
    out = text
    for token, original in replacements:
        def _repl(_m: re.Match[str], val: str = original) -> str:
            return val

        out = re.sub(re.escape(token), _repl, out, flags=re.IGNORECASE)
    return out


class LiveCommerceExtractor:
    """Extracts selling script signals from Indonesian live-commerce transcripts & copy."""

    def __init__(
        self,
        normalizer: IndoNormalizer | None = None,
        known_brands: Iterable[str] | None = None,
    ) -> None:
        self.normalizer = normalizer or IndoNormalizer(mask_pii=False)
        self.known_brands: list[str] = sorted(
            {b.strip() for b in (known_brands or []) if b and b.strip()},
            key=len,
            reverse=True,
        )
        self._brand_patterns: list[tuple[str, re.Pattern[str]]] = [
            (brand, re.compile(rf"\b{re.escape(brand)}\b", re.IGNORECASE))
            for brand in self.known_brands
        ]

    def extract(self, text: str) -> SellingScriptAnalysis:
        """Normalize text and extract benefits, promos, CTAs, urgency cues, and brands."""
        raw_text = "" if text is None else str(text)
        protected_raw, brand_repls = _protect_brands(raw_text, self._brand_patterns)
        normalized_text = _restore_brands(self.normalizer.normalize(protected_raw), brand_repls)

        signals: list[SellingSignal] = []

        def _collect(
            patterns: tuple[re.Pattern[str], ...],
            category: str,
            target_text: str,
            confidence: float = 0.95,
        ) -> list[str]:
            found: list[str] = []
            for pat in patterns:
                for m in pat.finditer(target_text):
                    phrase = m.group(0).strip()
                    if not phrase:
                        continue
                    meta: dict[str, Any] = {}
                    if category == "promo":
                        pct = re.search(r"(\d{1,3})\s*%", phrase)
                        if pct:
                            meta["discount_pct"] = int(pct.group(1))
                    signals.append(
                        SellingSignal(
                            category=category,
                            phrase=phrase,
                            start=m.start(),
                            end=m.end(),
                            confidence=confidence,
                            metadata=meta,
                        )
                    )
                    found.append(phrase)
            return _dedupe_preserve_order(found)

        benefits = _collect(_BENEFIT_PATTERNS, "benefit", normalized_text, confidence=0.92)
        promos = _collect(_PROMO_PATTERNS, "promo", normalized_text, confidence=0.97)
        ctas = _collect(_CTA_PATTERNS, "cta", normalized_text, confidence=0.98)
        urgency_cues = _collect(_URGENCY_PATTERNS, "urgency", normalized_text, confidence=0.95)

        brand_hits: list[str] = []
        for canonical_brand, pat in self._brand_patterns:
            for m in pat.finditer(raw_text):
                signals.append(
                    SellingSignal(
                        category="brand_mention",
                        phrase=canonical_brand,
                        start=m.start(),
                        end=m.end(),
                        confidence=0.99,
                        metadata={"matched_text": m.group(0), "source": "known_brands"},
                    )
                )
                brand_hits.append(canonical_brand)

        for m in _ETALASE_REF_PATTERN.finditer(normalized_text):
            ref = m.group(0).strip()
            signals.append(
                SellingSignal(
                    category="brand_mention",
                    phrase=ref,
                    start=m.start(),
                    end=m.end(),
                    confidence=0.85,
                    metadata={"source": "etalase_sku_ref"},
                )
            )
            brand_hits.append(ref)

        brand_mentions = _dedupe_preserve_order(brand_hits)
        signals.sort(key=lambda s: (s.start, -(s.end - s.start)))

        word_count = max(len(normalized_text.split()), 1)
        cta_density = round((len(ctas) / word_count) * 100.0, 2)

        # Persuasive selling script completeness score (0.0 - 1.0)
        score = 0.0
        if benefits:
            score += 0.30
        if promos:
            score += 0.25
        if ctas:
            score += 0.25
        if urgency_cues:
            score += 0.15
        if brand_mentions:
            score += 0.05
        script_score = round(min(score, 1.0), 4)

        return SellingScriptAnalysis(
            raw_text=raw_text,
            normalized_text=normalized_text,
            benefits=benefits,
            promos=promos,
            ctas=ctas,
            urgency_cues=urgency_cues,
            brand_mentions=brand_mentions,
            signals=signals,
            cta_density=cta_density,
            has_promo=bool(promos),
            has_urgency=bool(urgency_cues),
            script_score=script_score,
        )

    def extract_batch(self, texts: Iterable[str]) -> list[SellingScriptAnalysis]:
        """Extract selling signals across a batch of scripts or transcript segments."""
        return [self.extract(t) for t in texts]


class TranscriptCleaner:
    """Batch and streaming transcript cleaner for Indonesian live-commerce & Studio AI."""

    def __init__(
        self,
        normalizer: IndoNormalizer | None = None,
        remove_timestamps: bool = True,
        remove_speaker_labels: bool = True,
        remove_fillers: bool = True,
        collapse_stutters: bool = True,
        deduplicate_consecutive: bool = True,
        fix_asr_artifacts: bool = True,
        preserve_slang: bool = False,
        known_brands: Iterable[str] | None = None,
    ) -> None:
        self.normalizer = normalizer or IndoNormalizer(mask_pii=True)
        self.remove_timestamps = remove_timestamps
        self.remove_speaker_labels = remove_speaker_labels
        self.remove_fillers = remove_fillers
        self.collapse_stutters = collapse_stutters
        self.deduplicate_consecutive = deduplicate_consecutive
        self.fix_asr_artifacts = fix_asr_artifacts
        self.preserve_slang = preserve_slang
        self.known_brands: list[str] = sorted(
            {b.strip() for b in (known_brands or []) if b and b.strip()},
            key=len,
            reverse=True,
        )
        self._brand_patterns: list[tuple[str, re.Pattern[str]]] = [
            (brand, re.compile(rf"\b{re.escape(brand)}\b", re.IGNORECASE))
            for brand in self.known_brands
        ]

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Approximate LLM subword token count (words + punctuation units)."""
        if not text.strip():
            return 0
        return len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))

    def clean_segment(self, segment: str) -> tuple[str, int]:
        """Clean a single transcript segment.

        Returns:
            Tuple of (cleaned_text, filler_removals_count).
        """
        text = "" if segment is None else str(segment)
        filler_count = 0

        if self.remove_timestamps:
            text = _TIMESTAMP_PATTERN.sub(" ", text)

        if self.remove_speaker_labels:
            text = _SPEAKER_PREFIX_PATTERN.sub("", text)

        if self.fix_asr_artifacts:
            text = fix_asr_phonetic_artifacts(text, known_brands=self.known_brands)

        if self.remove_fillers:
            matches = _FILLER_PATTERN.findall(text)
            filler_count += len(matches)
            text = _FILLER_PATTERN.sub(" ", text)

        if self.collapse_stutters:
            text = _STUTTER_PATTERN.sub(r"\1", text)

        if self.preserve_slang:
            cleaned = text
        else:
            protected_text, brand_repls = _protect_brands(text, self._brand_patterns)
            cleaned = _restore_brands(self.normalizer.normalize(protected_text), brand_repls)
        cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
        cleaned = re.sub(r" +", " ", cleaned).strip()
        return cleaned, filler_count

    def clean_stream(self, segments: Iterable[str]) -> Iterator[str]:
        """Yield cleaned transcript segments lazily for streaming ASR pipelines."""
        prev_cleaned: str | None = None
        for seg in segments:
            cleaned, _ = self.clean_segment(seg)
            if not cleaned:
                continue
            if self.deduplicate_consecutive and cleaned == prev_cleaned:
                continue
            prev_cleaned = cleaned
            yield cleaned

    def clean_batch(
        self, segments: Iterable[str]
    ) -> tuple[list[str], TranscriptCleaningStats]:
        """Clean a batch of transcript segments and compute token-savings metrics."""
        cleaned_segments: list[str] = []
        raw_chars = 0
        cleaned_chars = 0
        raw_tokens = 0
        cleaned_tokens = 0
        filler_removals = 0
        duplicates_removed = 0
        segments_processed = 0
        prev_cleaned: str | None = None

        for seg in segments:
            segments_processed += 1
            raw_str = "" if seg is None else str(seg)
            raw_chars += len(raw_str)
            raw_tokens += self._estimate_tokens(raw_str)

            cleaned, fillers = self.clean_segment(raw_str)
            filler_removals += fillers

            if not cleaned:
                continue
            if self.deduplicate_consecutive and cleaned == prev_cleaned:
                duplicates_removed += 1
                continue

            prev_cleaned = cleaned
            cleaned_segments.append(cleaned)
            cleaned_chars += len(cleaned)
            cleaned_tokens += self._estimate_tokens(cleaned)

        tokens_saved = max(raw_tokens - cleaned_tokens, 0)
        token_savings_pct = (
            round((tokens_saved / raw_tokens) * 100.0, 2) if raw_tokens > 0 else 0.0
        )
        chars_saved = max(raw_chars - cleaned_chars, 0)
        chars_saved_pct = (
            round((chars_saved / raw_chars) * 100.0, 2) if raw_chars > 0 else 0.0
        )

        stats = TranscriptCleaningStats(
            segments_processed=segments_processed,
            segments_kept=len(cleaned_segments),
            raw_chars=raw_chars,
            cleaned_chars=cleaned_chars,
            raw_tokens=raw_tokens,
            cleaned_tokens=cleaned_tokens,
            tokens_saved=tokens_saved,
            token_savings_pct=token_savings_pct,
            chars_saved_pct=chars_saved_pct,
            filler_removals=filler_removals,
            duplicate_segments_removed=duplicates_removed,
        )
        return cleaned_segments, stats
