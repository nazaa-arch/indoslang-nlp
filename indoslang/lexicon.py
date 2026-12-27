"""Aho-Corasick lexicon matching engine for IndoSlang-NLP.

Provides single-pass multi-word and slang replacement with O(N + Z) complexity,
supporting ahocorasick-rs, pure-Python Trie fallback, and context-aware
disambiguation for ambiguous Indonesian abbreviations.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Try importing ahocorasick-rs, with fallback to pure-Python Trie
try:
    import ahocorasick_rs
    HAS_AHOCORASICK_RS = True
except ImportError:
    ahocorasick_rs = None  # type: ignore
    HAS_AHOCORASICK_RS = False

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_.\-]+")

# Built-in contextual cues for high-frequency ambiguous Indonesian abbreviations
_PRONOUN_CLAUSE_CUES: frozenset[str] = frozenset({
    "kamu", "aku", "gw", "gue", "saya", "dia", "mereka", "kita", "kami", "lu", "lo",
    "yang", "yg", "satu", "dua", "doang", "aja", "saja", "bisa", "bs", "mau", "ada",
    "punya", "tau", "tahu", "bilang", "ngomong", "cuma", "bgt", "banget", "sih",
    "tapi", "tetapi", "tp", "kan", "ya", "kok", "lah", "karena", "krn", "sama",
    "pergi", "jalan", "makan", "tidur", "nonton", "ngumpul", "kumpul", "ketemu",
    "sebentar", "lagi", "sudah", "belum", "tidak", "gak", "ga", "enggak", "nggak",
})

_CONTEXT_RULES: dict[str, list[tuple[str, frozenset[str], frozenset[str]]]] = {
    # token -> list of (target_or_KEEP, left_cues, right_cues)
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

_UNIT_TOKENS: frozenset[str] = frozenset({"cm", "mm", "m", "km", "ml", "l", "g", "gr", "kg", "mg"})


@dataclass
class LexiconEntry:
    """A single normalized vocabulary mapping."""
    pattern: str
    normalized: str
    category: str
    confidence: float
    ambiguous: bool
    source: str
    is_multiword: bool
    context_hint: list[str] = field(default_factory=list)
    senses: list[dict[str, Any]] = field(default_factory=list)


class PureTrieNode:
    """Trie node for pure-Python fallback."""
    def __init__(self) -> None:
        self.children: dict[str, PureTrieNode] = {}
        self.pattern_indices: list[int] = []


class PureTrieMatcher:
    """Pure-Python fallback trie matcher when ahocorasick-rs is unavailable."""

    def __init__(self, patterns: list[str]) -> None:
        self.patterns = patterns
        self.root = PureTrieNode()
        for idx, pat in enumerate(patterns):
            node = self.root
            for ch in pat:
                if ch not in node.children:
                    node.children[ch] = PureTrieNode()
                node = node.children[ch]
            node.pattern_indices.append(idx)

    def find_matches_as_indexes(self, text: str, overlapping: bool = True) -> list[tuple[int, int, int]]:
        """Find matches in text, returning list of (pattern_idx, start, end)."""
        matches: list[tuple[int, int, int]] = []
        text_len = len(text)

        for i in range(text_len):
            node = self.root
            j = i
            while j < text_len and text[j] in node.children:
                node = node.children[text[j]]
                j += 1
                if node.pattern_indices:
                    for pat_idx in node.pattern_indices:
                        matches.append((pat_idx, i, j))

        return matches


class LexiconMatcher:
    """Compiles and executes single-pass lexicon substitution."""

    def __init__(
        self,
        ambiguity_mode: str = "conservative",
        translate_indoglish: bool = False,
        extra_lexicons: list[str | Path] | None = None,
        custom_entries: dict[str, LexiconEntry] | None = None,
        custom_lexicon: dict[str, str] | None = None,
    ) -> None:
        self.ambiguity_mode = ambiguity_mode
        self.translate_indoglish = translate_indoglish
        self.extra_lexicons = extra_lexicons or []
        self.custom_lexicon = custom_lexicon or {}
        self.automaton: Any = None

        # Load all entries
        if custom_entries is not None:
            self.entries = custom_entries
        else:
            self.entries = self._load_all_dictionaries()

        # Apply in-memory custom_lexicon overrides (highest priority)
        for key, target in self.custom_lexicon.items():
            pat = key.lower().strip()
            if not pat:
                continue
            self.entries[pat] = LexiconEntry(
                pattern=pat,
                normalized=target,
                category="general",
                confidence=1.0,
                ambiguous=False,
                source="custom_lexicon",
                is_multiword=" " in pat,
                context_hint=[],
                senses=[{"normalized": target, "category": "general", "confidence": 1.0}],
            )

        # Build patterns and automaton
        self._compile_automaton()

    def _load_all_dictionaries(self) -> dict[str, LexiconEntry]:
        """Load default dictionaries and apply any extra lexicons."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        dict_dir = os.path.join(base_dir, "data", "dictionaries")

        default_files = [
            os.path.join(dict_dir, "abbreviations.json"),
            os.path.join(dict_dir, "slang_base.json"),
            os.path.join(dict_dir, "indoglish.json"),
            os.path.join(dict_dir, "regional_slang.json"),
            os.path.join(dict_dir, "live_commerce.json"),
        ]

        entries: dict[str, LexiconEntry] = {}

        # 1. Load default dictionaries
        for path in default_files:
            if os.path.exists(path):
                self._load_json_dict(path, entries)

        # 2. Load extra lexicons (highest priority, overwriting defaults)
        for extra in self.extra_lexicons:
            if os.path.exists(extra):
                self._load_json_dict(str(extra), entries)

        return entries

    def _load_json_dict(self, path: str, target: dict[str, LexiconEntry]) -> None:
        """Parse dictionary JSON and load into entry map."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for word, val in data.items():
            senses = val.get("senses", [])
            if not senses:
                continue

            # Pick sense based on highest confidence
            best_sense = max(senses, key=lambda s: s.get("confidence", 0.0))
            is_multi = " " in word
            entry = LexiconEntry(
                pattern=word.lower(),
                normalized=best_sense.get("normalized", word),
                category=best_sense.get("category", "general"),
                confidence=best_sense.get("confidence", 1.0),
                ambiguous=val.get("ambiguous", False),
                source=val.get("source", "lexicon"),
                is_multiword=is_multi,
                context_hint=best_sense.get("context_hint", []),
                senses=list(senses),
            )
            target[word.lower()] = entry

    def _compile_automaton(self) -> None:
        """Filter patterns based on mode and compile Aho-Corasick automaton."""
        active_entries: list[LexiconEntry] = []

        for entry in self.entries.values():
            # 1. Filter Indoglish if translate_indoglish is False
            if entry.category == "indoglish" and not self.translate_indoglish:
                continue

            # 2. Ambiguity mode filter
            # conservative: skip ambiguous or low-confidence single words
            # context_aware: INCLUDE them so replace() disambiguates via context window
            # aggressive: include everything and pick highest-confidence sense
            if (
                self.ambiguity_mode == "conservative"
                and not entry.is_multiword
                and (entry.ambiguous or entry.confidence < 0.98)
            ):
                continue

            active_entries.append(entry)

        self.active_entries = active_entries
        self.patterns = [e.pattern for e in active_entries]

        if not self.patterns:
            self.automaton = None
            return

        if HAS_AHOCORASICK_RS and ahocorasick_rs is not None:
            self.automaton = ahocorasick_rs.AhoCorasick(self.patterns)
            self.is_rs = True
        else:
            self.automaton = PureTrieMatcher(self.patterns)
            self.is_rs = False

    def __getstate__(self) -> dict[str, Any]:
        """Exclude unpickleable AhoCorasick extension object from state for pickling/multiprocessing."""
        state = self.__dict__.copy()
        state["automaton"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state and recompile AhoCorasick automaton."""
        self.__dict__.update(state)
        self._compile_automaton()

    @staticmethod
    def _extract_context_window(text: str, start: int, end: int, window: int = 4) -> tuple[list[str], list[str], str]:
        """Extract surrounding ±window lowercase tokens and raw window slice."""
        left_raw = text[max(0, start - 64) : start]
        right_raw = text[end : min(len(text), end + 64)]
        left_tokens = [t.lower() for t in _TOKEN_RE.findall(left_raw)][-window:]
        right_tokens = [t.lower() for t in _TOKEN_RE.findall(right_raw)][:window]
        raw_window = text[max(0, start - 32) : min(len(text), end + 32)].lower()
        return left_tokens, right_tokens, raw_window

    def _disambiguate_context(
        self,
        entry: LexiconEntry,
        text: str,
        start: int,
        end: int,
    ) -> tuple[str | None, str]:
        """Resolve an ambiguous entry using its surrounding context window.

        Returns:
            Tuple of (replacement_or_None_to_keep_original, rule_source).
        """
        left_tokens, right_tokens, raw_window = self._extract_context_window(text, start, end)
        pat = entry.pattern

        # 1. Numeric-unit guard: immediate left token is a number -> keep original unit
        if pat in _UNIT_TOKENS and left_tokens:
            last_left = left_tokens[-1]
            if re.fullmatch(r"\d+(?:[.,]\d+)?", last_left):
                return None, f"context_aware_unit_guard_{pat}"

        # 2. Check doctor title abbreviation ("dr." or "dr <Name>")
        if pat == "dr" and end < len(text) and text[end] == ".":
            return None, "context_aware_title_guard_dr"

        # 3. Check explicit context_hint patterns from the lexicon JSON senses
        senses = entry.senses or [
            {"normalized": entry.normalized, "category": entry.category, "confidence": entry.confidence, "context_hint": entry.context_hint}
        ]
        hint_scores: dict[str, float] = {}
        sense_categories: dict[str, str] = {}
        for sense in senses:
            norm = str(sense.get("normalized", pat))
            cat = str(sense.get("category", "general"))
            sense_categories[norm] = cat
            score = 0.0
            for hint in sense.get("context_hint", []):
                hint_str = str(hint).lower()
                if not hint_str:
                    continue
                # Support regex hints like r"\d+ ?cm" or phrase hints like "cm kamu"
                if any(ch in hint_str for ch in ("\\", "+", "?", "*", "[", "(")):
                    try:
                        if re.search(hint_str, raw_window):
                            score += 2.5
                    except re.error:
                        if hint_str in raw_window:
                            score += 2.0
                else:
                    if hint_str in raw_window:
                        score += 2.5
                    else:
                        # Token overlap against hint words excluding target pattern itself
                        hint_words = {w for w in hint_str.split() if w != pat}
                        overlap = hint_words & (set(left_tokens) | set(right_tokens))
                        if overlap:
                            score += 0.9 * len(overlap)
            if score > 0.0:
                hint_scores[norm] = hint_scores.get(norm, 0.0) + score

        # 4. Apply built-in Indonesian contextual rules for high-frequency homographs
        rules = _CONTEXT_RULES.get(pat)
        if rules:
            left_set = set(left_tokens)
            right_set = set(right_tokens)
            for target, l_cues, r_cues in rules:
                l_hits = len(left_set & l_cues)
                r_hits = len(right_set & r_cues)
                rule_score = (l_hits * 1.1) + (r_hits * 1.1)
                if rule_score > 0.0:
                    hint_scores[target] = hint_scores.get(target, 0.0) + rule_score

        if not hint_scores:
            # No contextual evidence -> preserve original token safely
            return None, "context_aware_abstain"

        # Pick winning sense (must clear minimum confidence threshold)
        winner, best_score = max(hint_scores.items(), key=lambda kv: kv[1])
        if best_score < 0.85:
            return None, "context_aware_abstain"

        if winner == "__KEEP__" or sense_categories.get(winner) == "unit":
            return None, f"context_aware_keep_{pat}"

        return winner, f"context_aware_disambiguated_{entry.category}"

    def replace(self, text: str, trace_records: list[dict[str, Any]] | None = None) -> str:
        """Replace all matched lexicon patterns in text respecting word boundaries."""
        if not text or not self.patterns or self.automaton is None:
            return text

        # Get all pattern matches with overlap
        matches = self.automaton.find_matches_as_indexes(text, overlapping=True)
        if not matches:
            return text

        text_len = len(text)
        valid_matches: list[tuple[int, int, int]] = []

        # Filter matches for word boundary
        for pat_idx, start, end in matches:
            # Check left boundary: start == 0 or previous char is not alnum
            left_ok = (start == 0) or not (text[start - 1].isalnum() or text[start - 1] == "_")
            # Check right boundary: end == text_len or next char is not alnum
            right_ok = (end == text_len) or not (text[end].isalnum() or text[end] == "_")

            if left_ok and right_ok:
                valid_matches.append((pat_idx, start, end))

        if not valid_matches:
            return text

        # Sort valid matches: start ASC, length DESC (greedy leftmost-longest)
        valid_matches.sort(key=lambda m: (m[1], -(m[2] - m[1])))

        # Resolve overlaps
        selected: list[tuple[int, int, int]] = []
        last_end = 0
        for m in valid_matches:
            if m[1] >= last_end:
                selected.append(m)
                last_end = m[2]

        # Reconstruct text with substitutions
        result_parts: list[str] = []
        cursor = 0
        for pat_idx, start, end in selected:
            entry = self.active_entries[pat_idx]
            orig_token = text[start:end]
            result_parts.append(text[cursor:start])

            rule_source = f"dict_{entry.category}_{entry.source}"
            replacement: str = entry.normalized

            # In context_aware mode, disambiguate ambiguous / low-confidence single-word entries
            # and also apply guardrails on known homographs (e.g., 'dr.', 'tv lg')
            needs_context = (
                self.ambiguity_mode == "context_aware"
                and not entry.is_multiword
                and (entry.ambiguous or entry.confidence < 0.98 or entry.pattern in _CONTEXT_RULES)
            )
            if needs_context:
                chosen, ctx_rule = self._disambiguate_context(entry, text, start, end)
                if chosen is None:
                    result_parts.append(orig_token)
                    cursor = end
                    continue
                replacement = chosen
                rule_source = ctx_rule

            result_parts.append(replacement)

            if trace_records is not None:
                trace_records.append({
                    "stage": "lexicon",
                    "original_token": orig_token,
                    "transformed_token": replacement,
                    "rule_source": rule_source,
                    "start": start,
                    "end": end,
                    "confidence": float(entry.confidence),
                })
            cursor = end

        result_parts.append(text[cursor:])
        return "".join(result_parts)
