"""Informal Indonesian morphology normalizer (`-in` suffix & `nge-` nasal prefix).

Resolves colloquial Indonesian verb derivations to standard Indonesian forms
using a curated, high-precision mapping verified for idempotency.
"""

from __future__ import annotations

import re

# Safe curated informal `-in` and `nge-` colloquial verb mappings
# Every target is a standard Indonesian word (idempotent: target is not a key).
DEFAULT_MORPHOLOGY_MAP: dict[str, str] = {
    # -in suffix verbs
    "ngertiin": "mengerti",
    "beliin": "belikan",
    "kirimin": "kirimkan",
    "kasihin": "berikan",
    "jelasin": "jelaskan",
    "bantuin": "bantu",
    "cobain": "coba",
    "bayarin": "bayarkan",
    "tanyain": "tanyakan",
    "pikirin": "pikirkan",
    "pastiin": "pastikan",
    "hubungin": "hubungi",
    "bukain": "bukakan",
    "tutupin": "tutupi",
    "siapin": "siapkan",
    "beresin": "bereskan",
    "cekkin": "periksa",
    "kerjain": "kerjakan",
    "dengerin": "dengarkan",
    "liatin": "lihat",
    "balikin": "kembalikan",
    "gantiin": "gantikan",
    "kurangin": "kurangi",
    "tambahin": "tambahkan",
    "masukin": "masukkan",
    "keluarin": "keluarkan",
    "nyalain": "nyalakan",
    "matiin": "matikan",
    "simpanin": "simpankan",
    "taruhin": "taruhkan",
    "ambilin": "ambilkan",
    "bawain": "bawakan",
    "urusin": "urus",
    "ingat2in": "ingatkan",
    "ingetin": "ingatkan",
    "rapihin": "rapikan",
    "bersihin": "bersihkan",
    "kotorin": "kotori",
    "rusakin": "rusakkan",
    "benerin": "perbaiki",
    "perbaikin": "perbaiki",
    "tungguin": "tunggu",
    "temenin": "temani",
    "ikutin": "ikuti",
    "jalanin": "jalankan",
    "mulaiin": "mulai",
    "selesaiin": "selesaikan",
    "habisin": "habiskan",
    "sebarin": "sebarkan",
    "bagiin": "bagikan",
    "pakaiin": "pakaikan",
    "pakein": "pakaikan",
    "cuciin": "cucikan",
    "masakin": "masakkan",
    "buatin": "buatkan",
    "bikinin": "buatkan",
    "tulisin": "tuliskan",
    "bacain": "bacakan",
    "hitungkan": "hitungkan",
    "hitungin": "hitungkan",
    "cekatin": "cekatkan",
    "rekomendasiin": "rekomendasikan",
    "infoin": "informasikan",
    "kabarin": "kabari",
    # nge- / ng- nasal prefix colloquial verbs
    "ngeliat": "melihat",
    "ngerti": "mengerti",
    "ngasih": "memberi",
    "ngambil": "mengambil",
    "ngirim": "mengirim",
    "ngecek": "mengecek",
    "ngechat": "mengirim pesan",
    "ngepost": "mengunggah",
    "ngeluh": "mengeluh",
    "ngantuk": "mengantuk",
    "nganggur": "menganggur",
    "ngapain": "melakukan apa",
    "ngikut": "mengikuti",
    "ngajak": "mengajak",
    "ngajar": "mengajar",
    "ngaku": "mengaku",
    "ngurus": "mengurus",
    "ngumpulin": "mengumpulkan",
    "ngumpul": "berkumpul",
    "ngejelasin": "menjelaskan",
    "ngebantu": "membantu",
    "ngebahas": "membahas",
    "ngebaca": "membaca",
    "nulis": "menulis",
    "nyari": "mencari",
    "nyampe": "sampai",
    "nyoba": "mencoba",
    "nyimpan": "menyimpan",
    "nyiapin": "menyiapkan",
    "ngabarin": "mengabari",
    "ngerjain": "mengerjakan",
    "ngirimkan": "mengirimkan",
    "nanya": "bertanya",
    "nonton": "menonton",
}

_ALPHA_TOKEN_RE = re.compile(r"\b[a-z]+\b")


class MorphologyNormalizer:
    """Normalizes informal Indonesian `-in` and `nge-` verbs safely and idempotently."""

    def __init__(
        self,
        vocab: set[str] | None = None,
        extra_map: dict[str, str] | None = None,
    ) -> None:
        self.vocab: set[str] = vocab or set()
        self.morph_map: dict[str, str] = dict(DEFAULT_MORPHOLOGY_MAP)
        if extra_map:
            for k, v in extra_map.items():
                self.morph_map[k.lower()] = v.lower()

    def normalize_token(self, token: str) -> str:
        """Normalize a single lowercase word token if it matches safe morphology rules."""
        low = token.lower()
        # Direct curated dictionary lookup (highest precision)
        mapped = self.morph_map.get(low)
        if mapped is not None:
            return mapped

        # Conservative suffix fallback: <stem>in -> <stem>kan / <stem>i if verified in vocab
        if len(low) >= 6 and low.endswith("in") and low not in self.vocab:
            stem = low[:-2]
            if stem not in self.vocab and len(stem) < 3:
                return token
            for suffix in ("kan", "i"):
                cand = stem + suffix
                if cand in self.vocab:
                    return cand

        return token

    def normalize_text(
        self,
        text: str,
        trace_records: list[dict[str, str]] | None = None,
    ) -> str:
        """Normalize informal Indonesian verb morphology across a text string."""
        if not text:
            return text

        def _repl(match: re.Match[str]) -> str:
            tok = match.group(0)
            norm = self.normalize_token(tok)
            if norm != tok and trace_records is not None:
                trace_records.append({
                    "stage": "morphology",
                    "original_token": tok,
                    "transformed_token": norm,
                    "rule_source": "informal_morphology_rule",
                })
            return norm

        return _ALPHA_TOKEN_RE.sub(_repl, text)
