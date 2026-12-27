"""Pluggable contextual disambiguation backends for IndoSlang-NLP v3.0.0.

Provides:
  - `DisambiguatorBackend`: Protocol for custom rule, statistical, ONNX, or LLM backends.
  - `RuleContextDisambiguator`: Deterministic rule + context_hint scorer (zero-dep).
  - `StatisticalNgramDisambiguator`: Lightweight smoothed bigram/trigram scorer using
    bundled Indonesian collocation weights (`context_ngrams.json`) plus `.fit(corpus)`.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any, Protocol, runtime_checkable

_UNIT_TOKENS: frozenset[str] = frozenset({"cm", "mm", "m", "km", "ml", "l", "g", "gr", "kg", "mg"})

_PRONOUN_CLAUSE_CUES: frozenset[str] = frozenset({
    "kamu", "aku", "gw", "gue", "saya", "dia", "mereka", "kita", "kami", "lu", "lo",
    "yang", "yg", "satu", "dua", "doang", "aja", "saja", "bisa", "bs", "mau", "ada",
    "punya", "tau", "tahu", "bilang", "ngomong", "cuma", "bgt", "banget", "sih",
    "tapi", "tetapi", "tp", "kan", "ya", "kok", "lah", "karena", "krn", "sama",
    "pergi", "jalan", "makan", "tidur", "nonton", "ngumpul", "kumpul", "ketemu",
    "sebentar", "lagi", "sudah", "belum", "tidak", "gak", "ga", "enggak", "nggak",
})

DEFAULT_CONTEXT_RULES: dict[str, list[tuple[str, frozenset[str], frozenset[str]]]] = {
    "cm": [
        ("__KEEP__", frozenset({"panjang", "lebar", "tinggi", "jarak", "ukuran", "diameter", "tebal", "sekitar", "plus", "minus"}), frozenset({"ke", "di", "dari"})),
        ("cuma", frozenset({"aku", "gw", "gue", "saya", "kamu", "dia", "kita", "kami", "yang", "yg", "itu", "ini", "hanya", "memang", "bisa", "mau", "punya", "ada", "sisa", "tinggal"}), frozenset({"kamu", "aku", "gw", "gue", "saya", "dia", "kita", "kami", "satu", "dua", "tiga", "doang", "aja", "saja", "bisa", "mau", "ada", "segini", "segitu", "itu", "ini", "bayar", "rp", "beli", "pakai", "nonton", "dengar", "lihat"})),
    ],
    "sm": [
        ("social media", frozenset({"akun", "main", "strategi", "admin", "tim", "marketing", "konten", "platform", "branding"}), frozenset({"marketing", "manager", "specialist", "strategist", "agency"})),
        ("sama", _PRONOUN_CLAUSE_CUES, _PRONOUN_CLAUSE_CUES),
    ],
    "pp": [
        ("profile picture", frozenset({"ganti", "pasang", "foto", "lihat", "pakai", "ubah", "hapus"}), frozenset({"baru", "keren", "lucu", "jelek", "kosong", "wa", "whatsapp", "ig", "instagram"})),
        ("pulang-pergi", frozenset({"tiket", "ongkos", "biaya", "naik", "pesawat", "kereta", "bus", "travel", "grab", "gojek", "jalan"}), frozenset({"jakarta", "bandung", "surabaya", "bali", "jogja", "murah", "mahal", "total"})),
    ],
    "ml": [
        ("mobile legends", frozenset({"mabar", "main", "push", "rank", "turnamen", "hero", "skin", "akun", "topup", "top"}), frozenset({"mabar", "bang", "rank", "mythic", "legend", "epic", "bareng", "seru"})),
        ("__KEEP__", frozenset({"botol", "ukuran", "isi", "volume", "kemasan", "netto", "air", "minum", "serum", "parfum", "susu", "sabun", "shampoo"}), frozenset()),
    ],
    "sma": [
        ("sekolah menengah atas", frozenset({"anak", "murid", "siswa", "lulus", "lulusan", "kelas", "seragam", "guru", "masuk", "waktu", "zaman", "jaman", "teman", "temen", "jurusan", "nilai", "ijazah"}), frozenset({"negeri", "swasta", "kelas", "ipa", "ips", "fav", "favorit", "jurusan"})),
        ("sama", frozenset({"pergi", "jalan", "makan", "ngumpul", "kumpul", "ketemu", "main", "nonton", "curhat", "ngobrol", "tidur", "bisa", "cocok", "beda", "gak", "ga", "tidak"}), frozenset({"kamu", "aku", "gw", "gue", "dia", "kita", "mereka", "pacar", "teman", "temen", "keluarga", "doi", "siapa", "sekali"})),
    ],
    "dr": [
        ("__KEEP__", frozenset({"pasien", "jadwal", "praktek", "praktik", "resep", "klinik", "rs", "saran", "kata", "konsul", "konsultasi", "tanya"}), frozenset({"sp", "spog", "spa", "sppd", "spkk", "drg"})),
        ("dari", frozenset({"baru", "datang", "pulang", "berangkat", "jauh", "dekat", "asal", "beli", "pesan", "kirim", "mulai", "lebih", "beda", "takut", "suka"}), frozenset({"rumah", "kantor", "kampus", "sekolah", "sana", "sini", "tadi", "kemarin", "kemaren", "pagi", "siang", "sore", "malam", "awal", "akhir", "dulu", "sekarang", "jakarta", "bandung", "surabaya", "bali", "online", "toko", "seller", "brand"})),
    ],
    "lg": [
        ("__KEEP__", frozenset({"tv", "monitor", "kulkas", "ac", "hp", "ponsel", "layar", "mesin", "merk", "merek", "brand", "produk"}), frozenset({"oled", "tv", "monitor", "kulkas", "inverter", "gram", "ultragear"})),
        ("lagi", _PRONOUN_CLAUSE_CUES, frozenset({"apa", "dimana", "di", "makan", "tidur", "kerja", "kuliah", "sibuk", "jalan", "nonton", "main", "bikin", "buat", "cari", "beli", "promo", "diskon", "live", "sakit", "sedih", "senang", "marah", "bingung", "ramai", "viral", "hits", "tren", "turun", "naik", "kosong", "ready"})),
    ],
}

CONTEXT_GUARDED_TOKENS: frozenset[str] = frozenset(DEFAULT_CONTEXT_RULES.keys())


@runtime_checkable
class DisambiguatorBackend(Protocol):
    """Protocol for pluggable disambiguators (rule, n-gram, ONNX, or LLM)."""

    def select_sense(
        self,
        token: str,
        senses: list[dict[str, Any]],
        left_context: list[str],
        right_context: list[str],
        raw_window: str = "",
        next_char: str = "",
    ) -> tuple[str | None, float, str]:
        """Select a normalized sense for an ambiguous token.

        Returns:
            Tuple of `(replacement_or_None_to_keep, confidence, rule_source)`.
        """
        ...


def _hard_guards(
    pat: str,
    left_context: list[str],
    next_char: str,
) -> tuple[bool, str]:
    """Shared deterministic safety guards (numeric units & doctor title)."""
    if pat in _UNIT_TOKENS and left_context:
        last_left = left_context[-1]
        if re.fullmatch(r"\d+(?:[.,]\d+)?", last_left):
            return True, f"context_aware_unit_guard_{pat}"
    if pat == "dr" and next_char == ".":
        return True, "context_aware_title_guard_dr"
    return False, ""


class RuleContextDisambiguator:
    """Zero-dependency deterministic rule and context-hint disambiguator."""

    def __init__(
        self,
        rules: dict[str, list[tuple[str, frozenset[str], frozenset[str]]]] | None = None,
        min_score: float = 0.85,
    ) -> None:
        self.rules = rules if rules is not None else DEFAULT_CONTEXT_RULES
        self.min_score = min_score

    def select_sense(
        self,
        token: str,
        senses: list[dict[str, Any]],
        left_context: list[str],
        right_context: list[str],
        raw_window: str = "",
        next_char: str = "",
    ) -> tuple[str | None, float, str]:
        pat = token.lower()
        guarded, guard_src = _hard_guards(pat, left_context, next_char)
        if guarded:
            return None, 0.99, guard_src

        hint_scores: dict[str, float] = {}
        sense_categories: dict[str, str] = {}
        left_set = set(left_context)
        right_set = set(right_context)
        combined = left_set | right_set
        raw_low = raw_window.lower()

        for sense in senses:
            norm = str(sense.get("normalized", pat))
            cat = str(sense.get("category", "general"))
            sense_categories[norm] = cat
            score = 0.0
            for hint in sense.get("context_hint", []):
                hint_str = str(hint).lower()
                if not hint_str:
                    continue
                if any(ch in hint_str for ch in ("\\", "+", "?", "*", "[", "(")):
                    try:
                        if re.search(hint_str, raw_low):
                            score += 2.5
                    except re.error:
                        if hint_str in raw_low:
                            score += 2.0
                else:
                    if hint_str in raw_low:
                        score += 2.5
                    else:
                        hint_words = {w for w in hint_str.split() if w != pat}
                        overlap = hint_words & combined
                        if overlap:
                            score += 0.9 * len(overlap)
            if score > 0.0:
                hint_scores[norm] = hint_scores.get(norm, 0.0) + score

        rules = self.rules.get(pat)
        if rules:
            for target, l_cues, r_cues in rules:
                l_hits = len(left_set & l_cues)
                r_hits = len(right_set & r_cues)
                rule_score = (l_hits * 1.1) + (r_hits * 1.1)
                if rule_score > 0.0:
                    hint_scores[target] = hint_scores.get(target, 0.0) + rule_score

        if not hint_scores:
            return None, 0.0, "context_aware_abstain"

        winner, best_score = max(hint_scores.items(), key=lambda kv: kv[1])
        if best_score < self.min_score:
            return None, round(min(best_score / 4.0, 0.5), 3), "context_aware_abstain"

        conf = round(min(0.65 + (best_score * 0.08), 0.99), 3)
        if winner == "__KEEP__" or sense_categories.get(winner) == "unit":
            return None, conf, f"context_aware_keep_{pat}"

        return winner, conf, "rule_disambiguated"


def load_context_ngrams(path: str | None = None) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Load bundled Indonesian collocation log-likelihood weights."""
    if path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base_dir, "data", "rules", "context_ngrams.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data: dict[str, dict[str, dict[str, dict[str, float]]]] = json.load(f)
    return data


class StatisticalNgramDisambiguator:
    """Zero-dependency smoothed bigram/trigram contextual disambiguator.

    Combines bundled Indonesian collocation weights (`context_ngrams.json`),
    lexicon sense priors (`log(p)`), optional user-supplied `ngram_weights`,
    and corpus learning via `.fit(labeled_examples)`.
    """

    def __init__(
        self,
        ngram_weights: dict[str, dict[str, dict[str, dict[str, float]]]] | None = None,
        min_margin: float = 0.25,
        decay: float = 0.72,
    ) -> None:
        self.weights: dict[str, dict[str, dict[str, dict[str, float]]]] = (
            ngram_weights if ngram_weights is not None else load_context_ngrams()
        )
        self.min_margin = min_margin
        self.decay = decay
        self._fallback = RuleContextDisambiguator()

    def fit(self, examples: Iterable[tuple[str, str, str]], smoothing: float = 1.0) -> StatisticalNgramDisambiguator:
        """Learn smoothed contextual log-likelihood weights from labeled examples.

        Each example is `(token, target_sense, sentence)`.
        """
        counts: dict[str, dict[str, dict[str, Counter[str]]]] = defaultdict(
            lambda: defaultdict(lambda: {"prev": Counter(), "next": Counter()})
        )
        sense_totals: dict[str, Counter[str]] = defaultdict(Counter)

        for token, sense, sentence in examples:
            tok = token.lower()
            words = re.findall(r"[a-z0-9_.\-]+", sentence.lower())
            for idx, w in enumerate(words):
                if w != tok:
                    continue
                sense_totals[tok][sense] += 1
                if idx > 0:
                    counts[tok][sense]["prev"][words[idx - 1]] += 1
                if idx + 1 < len(words):
                    counts[tok][sense]["next"][words[idx + 1]] += 1

        for tok, by_sense in counts.items():
            tok_weights = self.weights.setdefault(tok, {})
            for sense, dir_counts in by_sense.items():
                s_weights = tok_weights.setdefault(sense, {"prev": {}, "next": {}})
                denom = sense_totals[tok][sense] + smoothing
                for direction in ("prev", "next"):
                    for ctx_word, cnt in dir_counts[direction].items():
                        learned = math.log(1.0 + (cnt / denom) * 10.0)
                        s_weights.setdefault(direction, {})[ctx_word] = max(
                            s_weights.get(direction, {}).get(ctx_word, 0.0),
                            round(learned, 4),
                        )
        return self

    def select_sense(
        self,
        token: str,
        senses: list[dict[str, Any]],
        left_context: list[str],
        right_context: list[str],
        raw_window: str = "",
        next_char: str = "",
    ) -> tuple[str | None, float, str]:
        pat = token.lower()
        guarded, guard_src = _hard_guards(pat, left_context, next_char)
        if guarded:
            return None, 0.99, guard_src

        tok_table = self.weights.get(pat)
        if not tok_table:
            return self._fallback.select_sense(token, senses, left_context, right_context, raw_window, next_char)

        sense_categories: dict[str, str] = {}
        priors: dict[str, float] = {}
        for sense in senses:
            norm = str(sense.get("normalized", pat))
            sense_categories[norm] = str(sense.get("category", "general"))
            p = max(float(sense.get("confidence", 0.5)), 0.01)
            priors[norm] = 0.25 * math.log(p)

        scores: dict[str, float] = {}
        evidence_hits: dict[str, int] = {}

        for candidate, dirs in tok_table.items():
            prev_table = dirs.get("prev", {})
            next_table = dirs.get("next", {})
            score = priors.get(candidate, 0.0)
            hits = 0

            # Distance-decayed left window scoring
            for dist, word in enumerate(reversed(left_context)):
                w = prev_table.get(word)
                if w is not None:
                    score += w * (self.decay ** dist)
                    hits += 1

            # Distance-decayed right window scoring
            for dist, word in enumerate(right_context):
                w = next_table.get(word)
                if w is not None:
                    score += w * (self.decay ** dist)
                    hits += 1

            if hits > 0:
                scores[candidate] = score
                evidence_hits[candidate] = hits

        if not scores:
            return self._fallback.select_sense(token, senses, left_context, right_context, raw_window, next_char)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        winner, best_score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best_score - runner_up

        if best_score < self.min_margin or (len(ranked) > 1 and margin < 0.2):
            return self._fallback.select_sense(token, senses, left_context, right_context, raw_window, next_char)

        # Logistic calibration into [0.55, 0.99]
        prob = 1.0 / (1.0 + math.exp(-max(min(margin + 0.3 * evidence_hits[winner], 5.0), -5.0)))
        conf = round(min(max(prob, 0.55), 0.99), 3)

        if winner == "__KEEP__" or sense_categories.get(winner) == "unit":
            return None, conf, f"ngram_keep_{pat}"

        return winner, conf, "ngram_disambiguated"


def resolve_disambiguator(backend: str | DisambiguatorBackend | None) -> DisambiguatorBackend:
    """Resolve a disambiguator name or custom instance into a `DisambiguatorBackend`."""
    if backend is None or backend == "rule":
        return RuleContextDisambiguator()
    if backend == "ngram":
        return StatisticalNgramDisambiguator()
    if hasattr(backend, "select_sense"):
        return backend
    raise ValueError(
        f"Invalid disambiguator '{backend}'. Expected 'rule', 'ngram', or a DisambiguatorBackend object."
    )
