# 📝 Changelog

Semua perubahan penting pada proyek **IndoSlang-NLP** dicatat di dokumen ini sesuai standar [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) dan [Semantic Versioning](https://semver.org/).

## [3.0.0] - 2026-12-28

### Breaking Changes & Migration (v2.x → v3.0.0)
- Logika disambiguasi kontekstual diekstrak dari `LexiconMatcher` ke modul pluggable `indoslang.disambiguator`. Pengguna dapat memilih `"rule"` (default), `"ngram"`, atau objek kustom yang mengimplementasikan `DisambiguatorBackend`.

### Ditambahkan (*Added*)
- `indoslang.disambiguator`: protokol `DisambiguatorBackend`, `RuleContextDisambiguator`, dan `StatisticalNgramDisambiguator` (memuat bobot kolokasi `indoslang/data/rules/context_ngrams.json` serta mendukung pelatihan korpus `.fit(examples)`).
- `indoslang.pipeline`: `IndoPipeline` (`run_batch`, `arun_batch`, `astream`) dan `BatchReport` (telemetri reduksi OOV, penggantian slang, PII ter-mask, indeks code-switching rata-rata, dan throughput).
- `indoslang.mcp_server`: server MCP JSON-RPC 2.0 over stdio tanpa dependensi eksternal (`indoslang-mcp`) dengan 5 tools (`normalize_indonesian_text`, `analyze_indonesian_affect`, `extract_live_commerce_signals`, `clean_asr_transcript`, `evaluate_batch_quality`) beserta `SKILL.md`.
- `indoslang.api`: microservice FastAPI opsional (`pip install "indoslang-nlp[api]"`) & subperintah CLI `indoslang serve` (`/health`, `/v1/normalize`, `/v1/batch`, `/v1/live-commerce/extract`, `/v1/transcript/clean`).
- Benchmark `benchmarks/gold_standard_eval.py` diperluas menjadi **200 kasus terstratifikasi** (Exact `68.5%`, Token `88.1%`, `context_protected` `92.0%`, `v3_extended` `76.0%`; throughput median **15,905.8 sentences/sec**).
- `CITATION.cff` dan pengujian baru `tests/test_disambiguator.py`, `tests/test_pipeline.py`, `tests/test_mcp_server.py`, `tests/test_api.py` (total **97 passed**).

## [2.0.0] - 2026-12-28

### Breaking Changes & Migration (v1.x → v2.0.0)
- `pandas` dihapus dari dependensi inti (`dependencies` sekarang hanya `ahocorasick-rs`, `regex`, `platformdirs`). Untuk integrasi dataframe, pasang `pip install "indoslang-nlp[pandas]"` atau `"indoslang-nlp[polars]"`. CLI CSV/TSV sekarang memakai modul stdlib `csv`.
- `TraceStep` menambahkan field opsional `start: int = -1`, `end: int = -1`, dan `confidence: float = 1.0` untuk pelacakan offset karakter.
- Classifier PyPI dinaikkan ke `Development Status :: 5 - Production/Stable`.

### Ditambahkan (*Added*)
- `indoslang.config`: `NormalizerConfig` (immutable frozen dataclass dengan validasi, `config_hash`, `to_dict`, `from_dict`) dan 5 `PRESETS` domain bawaan (`social_media`, `live_commerce`, `sentiment`, `llm_clean`, `strict_baku`).
- `IndoNormalizer.from_preset(name, **overrides)` dan `IndoNormalizer(config=cfg)`.
- `NormalizedDoc.to_dict()`, `NormalizedDoc.to_json()`, `NormalizedDoc.changed`, dan `NormalizedDoc.stats`.
- Injeksi kamus in-memory via `custom_lexicon: dict[str, str]` serta pipeline hooks via `IndoNormalizer.register_hook("pre_clean" | "pre_lexicon" | "post_lexicon" | "post_restore", fn)`.
- Modul opsional `indoslang.polars_ext` (`normalize_polars_series`, `normalize_polars_df`).
- Flag `--preset` pada CLI `indoslang normalize` dan `indoslang analyze`.
- Pengujian baru `tests/test_v2_architecture.py`.

## [1.2.0] - 2026-12-28

### Ditambahkan (*Added*)
- Modul baru `indoslang.morphology` (`MorphologyNormalizer`) untuk normalisasi morfologi informal Bahasa Indonesia (akhiran `-in` → `-kan`/`-i` dan prefiks nasal `nge-`/`ng-` terverifikasi kosakata, opt-in via `normalize_morphology=True`).
- Perluasan sinyal `AffectiveFeatures` pada `indoslang.affect`: `emoticon_positive_count`, `laughter_count` (`wkwk`, `haha`, `awokwok`, `ngakak`), `negation_count` & `negated_spans` (cakupan negasi), `intensifier_count`, dan heuristik `sarcasm_score` (`extract_post_normalization`).
- Modul baru `indoslang.codeswitch` (`CodeSwitchAnalyzer`, `CodeSwitchReport`, `CodeSwitchToken`) untuk penandaan token `ID`/`EN`/`SLANG`/`PROTECTED`/`NUM` beserta `code_switch_index` dan `IndoNormalizer.analyze_code_switching()`.
- Iterator streaming hemat memori: `IndoNormalizer.transform_stream()` dan `process_stream()`.
- Dukungan berkas `.jsonl`/`.ndjson` serta flag `--morphology` dan `--deduplicate` pada `indoslang normalize`, ditambah subperintah baru `indoslang analyze`.
- Pengujian baru `tests/test_morphology.py`, `tests/test_codeswitch.py`, dan perluasan `tests/test_affect.py` & `tests/test_cli.py`.

## [1.1.0] - 2026-12-28

### Ditambahkan (*Added*)
- Implementasi nyata mode disambiguasi `ambiguity_mode="context_aware"` pada `LexiconMatcher` menggunakan `context_hint` multi-sense, jendela konteks `±4` token, pelindung satuan numerik (`5 cm`, `30 ml`), pelindung gelar (`dr.`), pelindung merek (`monitor lg`), serta aturan kontekstual Bahasa Indonesia untuk homograf (`cm`, `sm`, `pp`, `ml`, `sma`, `dr`, `lg`).
- Opsi `deduplicate_words: bool = False` pada `IndoNormalizer` dan `IndoSlangTransformer` untuk mereduksi duplikasi kata berurutan pasca-leksikon (mis. `bgt bangeeet` → `banget`) tanpa merusak reduplikasi bertanda hubung (`buku-buku`).
- Perluasan kamus bawaan sebanyak **89 entri baru** (total **1.169 entri** tervalidasi skema & anti-chaining) mencakup slang Gen-Z/TikTok, e-commerce/fintech/logistik, slang daerah (Jawa, Sunda, Betawi, Minang), live-commerce, dan Indoglish.
- Perluasan benchmark `benchmarks/gold_standard_eval.py` dari 15 menjadi **150 kasus terstratifikasi** (6 kategori) dengan 95% Wilson Confidence Interval serta perbandingan mode `conservative` vs `context_aware`.
- Rangkaian pengujian baru `tests/test_context_aware.py`.

## [1.0.1] - 2026-12-28

### Diperbaiki (*Fixed*)
- Sinkronisasi `IndoNormalizer.LIB_VERSION` secara dinamis ke `indoslang._version.__version__` (sebelumnya hardcoded `"0.2.0"`).
- Sinkronisasi default `dict_version` pada `IndoSlangTransformer` (`"2026.11"` → `"2026.12"`).
- Perbaikan `IndoNormalizer.config_hash` agar mencakup seluruh opsi perilaku (`clean_social_tags`, `mask_pii`, `preserve_acronyms`, `translate_indoglish`, `extract_features`, dan `extra_lexicons`).
- Perbaikan `AffectiveFeatureExtractor.extract_pre_normalization` agar mengabaikan sentinel proteksi (`\x02p_\d+\x03`) saat menghitung `caps_ratio`.
- Perbaikan `PIIMasker`: mendukung format nomor HP bertanda kurung/titik (`(0812) 3456-7890`, `(+62) 812-3456-7890`, `0812.3456.7890`), menambahkan `is_valid_nik_structure()` (validasi kode provinsi/tanggal/serial Kemendagri), `strict_nik`, `mask_npwp` (`<TAX_ID>`), serta mencegah tabrakan NIK Jawa Timur (`35xx`) yang kebetulan lolos checksum Luhn.
- Pembaruan badge versi pada `README.md` (`v0.2.0` → `v1.0.1`) dan penambahan pengecekan `mypy indoslang` di CI GitHub Actions.

## [1.0.0] - 2026-12-27 (`update`)

### Stable Release
- Promoted to stable `v1.0.0` release.

## [0.2.0] - 2026-12-24

### Ditambahkan (*Added*)
- Kamus khusus e-commerce & live-commerce Indonesia (`indoslang/data/dictionaries/live_commerce.json`) dengan 65+ entri tervalidasi skema & bebas *chaining* (`co`, `co skrg`, `kak`, `gacor`, `keranjang kuning`, `ori`, `kw`, `rekomen`, `gratis ongkir`, `fyp`, `flashsale`, `bandling`, `vcr`, `bogo`, `murmer`, `boncos`, `gk`, `ngga`, `realpict`, `spil`, dll.).
- Modul baru `indoslang.live_commerce`:
  - `LiveCommerceExtractor` (`SellingSignal`, `SellingScriptAnalysis`) untuk ekstraksi sinyal *selling script* (manfaat produk, promo/diskon/voucher, CTA, urgensi stok, dan penyebutan merek/etalase) lengkap dengan `cta_density` dan `script_score`.
  - `TranscriptCleaner` (`TranscriptCleaningStats`) untuk pembersihan transkrip ASR live-commerce / Studio AI secara *batch* maupun *streaming* (`clean_stream`) lengkap dengan estimasi penghematan token (`token_savings_pct`).
- Subperintah CLI baru: `indoslang extract-signals` dan `indoslang clean-transcript`.
- Rangkaian pengujian baru `tests/test_live_commerce.py` (total 58 pengujian lulus) serta langkah `ruff==0.11.12` pada CI GitHub Actions.

## [0.1.0] - 2026-11-04

### Ditambahkan (*Added*)
- Implementasi arsitektur pipeline 10 tahap berurutan (*order-dependent*).
- Mesin sanitasi teks `TextCleaner` dengan normalisasi Unicode NFKC dan pembersihan karakter `Cf`.
- Deteksi dan masking privasi PII (`PIIMasker`) untuk ponsel Indonesia, email, mention `@user`, NIK (16 digit), dan kartu/rekening dengan validasi algoritma Luhn.
- Mekanisme perlindungan token `TokenProtector` untuk placeholder sistem, akronim resmi, dan pengecualian numerik (`100rb`, `2024`, `mp4`, `4k`, `3x`).
- Ekstraktor sinyal afektif `AffectiveFeatureExtractor` (caps ratio, tanda seru/tanya, emoticon negatif, dan elongasi).
- Mesin de-elongation adaptif `DeElongator` dengan kandidat per-run dan daftar putih kata baku rangkap.
- Dekoder leetspeak dan algospeak `LeetspeakDecoder` berbasis validasi kosakata.
- Resolusi reduplikasi dan klitik morfologis `ReduplicationResolver` (`temen2nya` $\rightarrow$ `teman-temannya`).
- Automaton pencocokan leksikon `LexiconMatcher` berbasis Aho-Corasick dengan fallback pure-Python trie.
- Pustaka kamus bawaan 1.000+ entri tervalidasi JSON schema (`abbreviations.json`, `slang_base.json`, `indoglish.json`, `regional_slang.json`).
- Integrasi Scikit-Learn Pipeline melalui `IndoSlangTransformer`.
- Antarmuka baris perintah (`indoslang normalize` dan `indoslang update-dicts`).
- Rangkaian pengujian unit, properti (Hypothesis), dan validasi skema (50 pengujian lulus).
- Skrip benchmark kecepatan dan pembanding baseline naif `re.sub`.
