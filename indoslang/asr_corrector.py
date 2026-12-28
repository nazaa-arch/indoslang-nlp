"""Research-grade Indonesian Live-Commerce ASR Error Correction & Evaluation.

Provides a deterministic, zero-dependency, 100% local three-stage post-ASR
correction pipeline designed for fast Indonesian live-commerce speech
(TikTok Shop / Shopee Live):

1. Hallucination stripping & ALL-CAPS run normalization (preserving acronyms).
2. High-precision phonetic phrase rewrite rules derived from real ASR errors.
3. Sliding-window (3-gram -> 2-gram -> 1-gram) Indonesian phonetic + Levenshtein
   fuzzy matching against a curated live-commerce domain lexicon and known brands,
   guarded by a protected common-Indonesian word list to avoid false positives.

Also includes standard Levenshtein WER (Word Error Rate) and CER (Character Error
Rate) helpers suitable for thesis/journal evaluation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from importlib.resources import files
from typing import Any

# Hallucination patterns commonly emitted by Whisper on silent/noisy tails
_ASR_HALLUCINATION_PATTERN = re.compile(
    r"(?:terima\s+kasih\s+(?:telah|sudah)\s+menonton|jangan\s+lupa\s+(?:like|subscribe)(?:\s+(?:dan|and)\s+subscribe)?|"
    r"subtitles?\s+by|amara\.org|selamat\s+menonton|sampai\s+jumpa\s+di\s+video|"
    r"thank\s+you\s+for\s+watching)(?=[\s.!?]*$)",
    re.IGNORECASE,
)

_ASR_KEEP_UPPER = frozenset(
    {"COD", "BPOM", "MUI", "WIB", "WITA", "WIT", "SKU", "LIVE", "OBS", "AI", "VIP", "QRIS"}
)
_ALL_CAPS_RUN_PATTERN = re.compile(r"\b(?:[A-Z]{4,}\s+){2,}[A-Z]{4,}(?:\s+[A-Z]{2,})*\b")

# Stage 2: High-precision phonetic phrase corrections for real live-commerce ASR errors
_ASR_PHONETIC_PHRASE_FIXES: tuple[tuple[re.Pattern[str], Any], ...] = (
    (re.compile(r"\bkali\s+anteng(?:gal|\s+ini)?\b", re.IGNORECASE), "kalian tinggal"),
    (re.compile(r"\btingle\b", re.IGNORECASE), "tinggal"),
    (re.compile(r"\bjuk\b(?=\s*,?\s*(?:bunda|aunty|onti|kak|kakak|langsung|gercep|checkout|cek))", re.IGNORECASE), "yuk"),
    (re.compile(r"\b(?:cek\s+at\s*[-–]?\s*mangan|cek\s+at)\b", re.IGNORECASE), "checkout payment"),
    (re.compile(r"\b(?:khusak|cekot|cek\s+out|ceko|check\s+out)\b", re.IGNORECASE), "checkout"),
    (re.compile(r"\b(?:ga\s+kyepin|tercapin|gercapin|garis\s+campain|garis\s+campai)\b", re.IGNORECASE), "gercepin"),
    (re.compile(r"\bgercap\b", re.IGNORECASE), "gercep"),
    (re.compile(r"\b(?:paymentay\s+menin|pemenay\s+manin|pemen\s+menin|payment\s+menin)\b", re.IGNORECASE), "payment-payment-in"),
    (re.compile(r"\bpemen\s*[-–]\s*pemen\b", re.IGNORECASE), "payment-payment"),
    (re.compile(r"\bpemenin\b", re.IGNORECASE), "payment-in"),
    (re.compile(r"\b(?:tunggula\s+malama|tunggulah\s+malama|tunggu\s+lamalama)\b", re.IGNORECASE), "tunggu lama-lama"),
    (re.compile(r"\b(?:flechial|flesel|flesh\s*sale|flashel|flash\s*sel)(nya)?\b", re.IGNORECASE), lambda m: "flash sale" + (m.group(1) or "")),
    (re.compile(r"\b(?:herga|hargan)\s+normal\b", re.IGNORECASE), "harga normal"),
    (re.compile(r"\bso\s+yang\s+bakat\b", re.IGNORECASE), "sayang banget"),
    (re.compile(r"\betalasi\b", re.IGNORECASE), "etalase"),
    (re.compile(r"\bkerajang\b", re.IGNORECASE), "keranjang"),
    (re.compile(r"\b(?:vaucer|vocer|faucer)\b", re.IGNORECASE), "voucher"),
    (re.compile(r"\b(?:onti|aunti)(?:\s*-\s*(?:onti|aunti))?\b", re.IGNORECASE), lambda m: "aunty-aunty" if "-" in m.group(0) else "aunty"),
    (re.compile(r"\b([ue])-(?=\1[a-z]{2,})", re.IGNORECASE), ""),
    (re.compile(r"\bbole-bole\b", re.IGNORECASE), "boleh-boleh"),
    (re.compile(r"\bturun\s+turun(?:\s+turunin|in)\b", re.IGNORECASE), "turun-turunin"),
    # Collapse duplicate hyphenated repetitions caused by phonetic rewrites (e.g. "gercepin-gercepin")
    (re.compile(r"\b(gercepin)(?:\s*-\s*\1)+\b", re.IGNORECASE), r"\1"),
)

# Curated Indonesian live-commerce domain lexicon for Stage 3 fuzzy phonetic matching
DEFAULT_LIVE_COMMERCE_LEXICON: tuple[str, ...] = (
    # Single-word core live-commerce terms
    "checkout",
    "etalase",
    "keranjang",
    "voucher",
    "diskon",
    "promo",
    "bundling",
    "cashback",
    "gercep",
    "gercepin",
    "payment",
    "payday",
    "bestseller",
    "restock",
    "original",
    "garansi",
    "manfaat",
    "keunggulan",
    "kualitas",
    "harga",
    "normal",
    "spesial",
    "terbatas",
    "kehabisan",
    "komentar",
    "komen",
    "bunda",
    "aunty",
    "kakak",
    "minyak",
    "telon",
    "serum",
    "skincare",
    "glowing",
    # Multi-word phrases (2-gram / 3-gram)
    "flash sale",
    "keranjang kuning",
    "keranjang belanja",
    "gratis ongkir",
    "harga normal",
    "harga promo",
    "harga coret",
    "harga spesial",
    "stok terbatas",
    "stok menipis",
    "siapa cepat",
    "tunggu lama-lama",
    "payment-in",
    "live ini",
    "check out",
    "turun-turunin",
    "sayang banget",
    "kalian tinggal",
)

# Protected common Indonesian words that must NEVER be rewritten by fuzzy matching
_COMMON_ID_WORDS: frozenset[str] = frozenset(
    {
        "aku", "anda", "angka", "apa", "atau", "aja", "ada", "akan", "awal", "akhir", "asli", "aslinya",
        "bagi", "bagus", "bantu", "banyak", "baru", "bawah", "beli", "belum", "benar", "berapa", "besar",
        "bisa", "boleh", "buat", "bukan", "bulan", "buruan", "bunda",
        "cara", "cek", "cepat", "coba", "cocok", "cuma",
        "dalam", "dan", "dapat", "dari", "daripada", "datang", "dengan", "di", "dia", "dulu",
        "enak", "engga", "enggak",
        "gratis", "gini", "gitu",
        "habis", "hari", "harga", "harganya", "harus", "hemat", "hingga", "hitung",
        "ini", "itu", "ikut", "isi",
        "jadi", "jam", "jangan", "jelas", "jika", "juga", "jumlah", "juta",
        "kak", "kakak", "kalau", "kali", "kalian", "kami", "kamu", "karena", "kata", "ke",
        "kembali", "kena", "kerja", "kirim", "kita", "klik", "komen", "kondisi", "kurang",
        "lagi", "langsung", "lama", "lebih", "lewat", "lihat", "live", "lumayan",
        "main", "malam", "mana", "masih", "masuk", "mau", "memang", "menit", "mereka", "minta", "murah",
        "naik", "nama", "nanti", "nya",
        "orang", "order", "ori",
        "promosi", "pada", "pagi", "pakai", "paket", "paling", "pasti", "pelan", "penuh", "per", "perlu",
        "pilih", "produk", "produknya", "punya",
        "ribu", "ribuan", "rumah",
        "saat", "saja", "sama", "sampai", "sangat", "satu", "saya", "sebelum", "sebenarnya", "sedang",
        "segera", "sekarang", "selalu", "selamat", "semua", "sendiri", "seperti", "sering", "sesuai",
        "siang", "siapa", "sini", "sisa", "soal", "soalnya", "sudah", "supaya",
        "tadi", "tahu", "tak", "tambah", "tanpa", "tapi", "tau", "teman", "tempat", "tetap", "tiap",
        "tidak", "tinggal", "toko", "total", "tunggu", "turun", "tutup",
        "udah", "untuk", "utama",
        "waktu", "warna",
        "ya", "yang", "yuk",
        # Short numbers/units
        "nol", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan", "sepuluh",
    }
)

def _load_standard_words() -> frozenset[str]:
    """Baca daftar kata baku bawaan paket."""
    vocabulary_file = files("indoslang") / "data" / "vocab" / "id_vocab_baku.txt"
    vocabulary_text = vocabulary_file.read_text(encoding="utf-8")
    standard_words = set()
    for line in vocabulary_text.splitlines():
        clean_word = line.strip().lower()
        if clean_word:
            standard_words.add(clean_word)
    return frozenset(standard_words)


_STANDARD_ID_WORDS = _load_standard_words()

_TOKEN_SPLIT_RE = re.compile(r"^([^\w]*)(.*?)([^\w]*)$", re.UNICODE)


def indo_phonetic_key(text: str) -> str:
    """Compute a deterministic Indonesian/Indoglish phonetic skeleton.

    Collapses common acoustic confusions emitted by multilingual ASR models
    (e.g. Whisper) on Indonesian live-commerce speech:
    - kh / ch / ck / c / q -> k
    - f / v -> p
    - sy / sh / z -> s
    - ny / ng -> n
    - th -> t
    - y -> i
    - ai / ay / ei / ey -> e
    - au / ou / ow -> o
    - silent 'h' removed
    - consecutive duplicate characters collapsed
    """
    s = (text or "").lower().strip()
    if not s:
        return ""
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Digraphs first (order matters)
    for src, dst in (
        ("kh", "k"),
        ("ch", "k"),
        ("ck", "k"),
        ("sy", "s"),
        ("sh", "s"),
        ("ny", "n"),
        ("ng", "n"),
        ("th", "t"),
        ("ai", "e"),
        ("ay", "e"),
        ("ei", "e"),
        ("ey", "e"),
        ("ao", "o"),
        ("au", "o"),
        ("ou", "o"),
        ("ow", "o"),
    ):
        s = s.replace(src, dst)

    # Single-char acoustic folding
    trans = str.maketrans({"c": "k", "q": "k", "f": "p", "v": "p", "z": "s", "y": "i"})
    s = s.translate(trans)

    # Drop silent 'h'
    s = s.replace("h", "")

    # Collapse repeated characters per token (e.g. "kkoott" -> "kot")
    s = re.sub(r"(.)\1+", r"\1", s)
    return s.strip()


def _levenshtein_distance(a: str, b: str) -> int:
    """Pure-Python Levenshtein edit distance on strings or token lists."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def _similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    dist = _levenshtein_distance(a, b)
    return 1.0 - (dist / float(max(len(a), len(b))))


def _normalize_eval_text(text: str) -> str:
    s = (text or "").lower()
    s = re.sub(r"[^\w\s-]", " ", s)
    s = s.replace("-", " ")
    return re.sub(r"\s+", " ", s).strip()


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute standard Word Error Rate (WER) via Levenshtein distance."""
    ref_words = _normalize_eval_text(reference).split()
    hyp_words = _normalize_eval_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    dist = _levenshtein_distance(ref_words, hyp_words)  # type: ignore[arg-type]
    return round(dist / float(len(ref_words)), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute standard Character Error Rate (CER) via Levenshtein distance."""
    ref_chars = _normalize_eval_text(reference).replace(" ", "")
    hyp_chars = _normalize_eval_text(hypothesis).replace(" ", "")
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    dist = _levenshtein_distance(ref_chars, hyp_chars)
    return round(dist / float(len(ref_chars)), 4)


def _normalize_caps_run(match: re.Match[str]) -> str:
    words = match.group(0).split()
    return " ".join(w if w in _ASR_KEEP_UPPER else w.lower() for w in words)


@dataclass
class ASRCorrectionTrace:
    """Audit record for a single post-ASR correction."""

    original: str
    corrected: str
    score: float
    method: str  # "hallucination" | "caps_norm" | "phrase_rule" | "fuzzy_phonetic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ASRCorrectionResult:
    """Output of IndonesianLiveASRCorrector.correct()."""

    raw_text: str
    corrected_text: str
    traces: list[ASRCorrectionTrace] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "corrected_text": self.corrected_text,
            "traces": [t.to_dict() for t in self.traces],
        }


_ID_SUFFIX_RE = re.compile(r"(?:nya|ku|mu)$", re.IGNORECASE)


class IndonesianLiveASRCorrector:
    """Three-stage local post-ASR corrector for Indonesian live-commerce speech."""

    def __init__(
        self,
        known_brands: Iterable[str] | None = None,
        extra_terms: Iterable[str] | None = None,
        unigram_threshold: float = 0.80,
        ngram_threshold: float = 0.75,
    ) -> None:
        self.unigram_threshold = unigram_threshold
        self.ngram_threshold = ngram_threshold

        # Preserve canonical casing for known brands
        self.known_brands: list[str] = sorted(
            {b.strip() for b in (known_brands or []) if b and b.strip()},
            key=len,
            reverse=True,
        )
        all_terms: list[tuple[str, bool]] = []
        seen_low: set[str] = set()
        for brand in self.known_brands:
            low = brand.lower()
            if low not in seen_low:
                seen_low.add(low)
                all_terms.append((brand, True))
        for term in (*DEFAULT_LIVE_COMMERCE_LEXICON, *(extra_terms or [])):
            t = (term or "").strip()
            low = t.lower()
            if t and low not in seen_low:
                seen_low.add(low)
                all_terms.append((t, False))

        # Index by n-gram token count (1, 2, 3) with precomputed phonetic keys
        self._lexicon: dict[int, list[tuple[str, str, str, bool]]] = {1: [], 2: [], 3: []}
        self._exact_low: set[str] = set()
        for canonical, is_brand in all_terms:
            low = canonical.lower()
            n_words = len(low.split())
            if n_words in self._lexicon:
                self._exact_low.add(low)
                self._lexicon[n_words].append(
                    (canonical, low, indo_phonetic_key(low), is_brand)
                )

    def _split_token(self, raw_tok: str) -> tuple[str, str, str]:
        m = _TOKEN_SPLIT_RE.match(raw_tok)
        if not m:
            return "", raw_tok, ""
        return m.group(1), m.group(2), m.group(3)

    def _match_ngram(self, phrase_low: str, n: int) -> tuple[str | None, float]:
        if phrase_low in self._exact_low:
            # Preserve brand canonical casing if exact lowercase hit
            for canonical, low, _, is_brand in self._lexicon[n]:
                if low == phrase_low and is_brand:
                    return canonical, 1.0
            return None, 0.0

        ph_key = indo_phonetic_key(phrase_low)
        if not ph_key:
            return None, 0.0

        threshold = self.unigram_threshold if n == 1 else self.ngram_threshold
        best_term: str | None = None
        best_score = 0.0

        for canonical, low, lex_ph, _is_brand in self._lexicon[n]:
            # Cheap length guard to stay fast on CPU
            if abs(len(ph_key) - len(lex_ph)) > max(2, int(len(lex_ph) * 0.4)):
                continue
            ph_sim = _similarity(ph_key, lex_ph)
            ch_sim = _similarity(phrase_low, low)
            score = 0.65 * ph_sim + 0.35 * ch_sim
            if score > best_score:
                best_score = score
                best_term = canonical

        if best_term is not None and best_score >= threshold:
            return best_term, round(best_score, 4)
        return None, 0.0

    def _is_protected_span(self, cores_low: list[str], n: int) -> bool:
        if n == 1:
            w = cores_low[0]
            if len(w) < 4 or w.isdigit():
                return True
            return w in _COMMON_ID_WORDS or w in _STANDARD_ID_WORDS
        # Protect multi-word spans ONLY when ALL tokens are common words and the
        # joined phrase isn't close to a multi-word brand/term (handled by threshold)
        if all(w in _COMMON_ID_WORDS or w.isdigit() for w in cores_low):
            return True
        # Don't fuzzy-merge punctuation-bearing/hyphenated compound words already clean
        return any(len(w) < 2 for w in cores_low)

    def correct(self, text: str) -> ASRCorrectionResult:
        """Apply the 3-stage post-ASR correction pipeline and return traces."""
        raw = "" if text is None else str(text)
        if not raw.strip():
            return ASRCorrectionResult(raw_text=raw, corrected_text="", traces=[])

        traces: list[ASRCorrectionTrace] = []
        work = raw

        # Stage 1a: Hallucination removal
        if _ASR_HALLUCINATION_PATTERN.search(work):
            def _drop_halluc(m: re.Match[str]) -> str:
                traces.append(ASRCorrectionTrace(m.group(0), "", 1.0, "hallucination"))
                return " "

            work = _ASR_HALLUCINATION_PATTERN.sub(_drop_halluc, work)

        # Stage 1b: ALL-CAPS shouting run normalization
        if _ALL_CAPS_RUN_PATTERN.search(work):
            def _lower_caps(m: re.Match[str]) -> str:
                repl = _normalize_caps_run(m)
                if repl != m.group(0):
                    traces.append(ASRCorrectionTrace(m.group(0), repl, 1.0, "caps_norm"))
                return repl

            work = _ALL_CAPS_RUN_PATTERN.sub(_lower_caps, work)

        # Stage 2: High-precision phonetic phrase rewrite rules
        for rx, rep in _ASR_PHONETIC_PHRASE_FIXES:
            def _apply_rule(m: re.Match[str], r: Any = rep) -> str:
                orig = m.group(0)
                val = r(m) if callable(r) else m.expand(r)
                if val != orig:
                    traces.append(ASRCorrectionTrace(orig, val, 1.0, "phrase_rule"))
                return val

            work = rx.sub(_apply_rule, work)

        work = re.sub(r"\s+([,.;:!?])", r"\1", work)
        work = re.sub(r" +", " ", work).strip()

        # Stage 3: Sliding-window (3-gram -> 2-gram -> 1-gram) fuzzy phonetic matcher
        tokens = work.split()
        out_tokens: list[str] = []
        i = 0
        total = len(tokens)
        while i < total:
            matched = False
            for n in (3, 2, 1):
                if i + n > total or not self._lexicon[n]:
                    continue
                window = tokens[i : i + n]
                # Never cross sentence boundaries inside multi-word fuzzy spans
                if n > 1 and any(tok.endswith((".", "!", "?", ",")) for tok in window[:-1]):
                    continue
                lead0, core0, trail0 = self._split_token(window[0])
                _, _, trail_last = self._split_token(window[-1])
                cores = [self._split_token(w)[1] for w in window]
                cores_low = [c.lower() for c in cores]
                # Skip hyphenated tokens already normalized in Stage 2 (e.g. "payment-payment-in")
                if any("-" in c for c in cores):
                    continue
                if n == 1 and not cores[0]:
                    continue
                if self._is_protected_span(cores_low, n):
                    continue
                phrase_low = " ".join(cores_low)
                # Preserve exact lexicon phrases that carry Indonesian possessive/enclitic suffixes (e.g. "flash salenya")
                if n > 1 and _ID_SUFFIX_RE.search(cores_low[-1]):
                    base_phrase = _ID_SUFFIX_RE.sub("", phrase_low)
                    if base_phrase in self._exact_low:
                        out_tokens.extend(window)
                        i += n
                        matched = True
                        break
                if n > 1 and phrase_low in self._exact_low:
                    # Keep exact clean multi-word match untouched (unless brand casing)
                    repl_exact, sc_exact = self._match_ngram(phrase_low, n)
                    if repl_exact is not None and repl_exact != " ".join(cores):
                        traces.append(
                            ASRCorrectionTrace(" ".join(cores), repl_exact, sc_exact, "fuzzy_phonetic")
                        )
                        out_tokens.append(f"{lead0}{repl_exact}{trail_last}")
                        i += n
                        matched = True
                        break
                    # Exact clean lexicon phrase: consume it as-is so inner words aren't rewritten
                    out_tokens.extend(window)
                    i += n
                    matched = True
                    break

                repl, score = self._match_ngram(phrase_low, n)
                if repl is not None:
                    orig_phrase = " ".join(cores)
                    if repl.lower() != orig_phrase.lower() or repl != orig_phrase:
                        traces.append(
                            ASRCorrectionTrace(orig_phrase, repl, score, "fuzzy_phonetic")
                        )
                        out_tokens.append(f"{lead0}{repl}{trail_last}")
                    else:
                        out_tokens.extend(window)
                    i += n
                    matched = True
                    break
            if not matched:
                out_tokens.append(tokens[i])
                i += 1

        corrected = re.sub(r"\s+([,.;:!?])", r"\1", " ".join(out_tokens))
        corrected = re.sub(r" +", " ", corrected).strip()
        return ASRCorrectionResult(raw_text=raw, corrected_text=corrected, traces=traces)
