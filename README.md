<div align="center">

<h1>🇮🇩 IndoSlang-NLP</h1>

### Hybrid Multi-Engine Indonesian Slang, Live-Commerce &amp; Text Normalization Platform

Normalize slang, abbreviations, leetspeak, elongation, and informal morphology deterministically or with contextual n-gram scoring — while preserving affective emotion/negation/sarcasm signals, tagging ID/EN/SLANG code-switching, protecting acronyms &amp; PII, and exposing CLI, MCP Server, and FastAPI interfaces.

<br>

[![Version](https://img.shields.io/badge/version-v3.0.0-3B82F6?style=flat-square)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Status](https://img.shields.io/badge/status-Production%2FStable-22C55E?style=flat-square)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-104%20passed-22C55E?style=flat-square)](tests/)
[![Throughput](https://img.shields.io/badge/throughput-15%2C906%20sent%2Fs-F59E0B?style=flat-square)](benchmarks/benchmark_speed.py)
[![License](https://img.shields.io/badge/license-MIT-3B82F6?style=flat-square)](LICENSE)

[**Quickstart**](#quickstart) · [**Architecture**](#v300-architecture) · [**Presets**](#domain-presets) · [**MCP &amp; API**](#mcp-server--fastapi-microservice) · [**Benchmarks**](#benchmarks--verification) · [**Migration**](#migration-guide-v1--v2--v3)

</div>

---

## What's New in v3.0.0

- **Hybrid Pluggable Disambiguation (`indoslang.disambiguator`)**: `DisambiguatorBackend` protocol with `RuleContextDisambiguator` (default, zero-dep), `StatisticalNgramDisambiguator` (smoothed bigram/trigram collocation scorer backed by `context_ngrams.json` + `.fit(corpus)`), and custom ONNX/LLM backend hooks.
- **Unified Async &amp; Telemetry Pipeline (`indoslang.pipeline`)**: `IndoPipeline` (`run_batch`, `arun_batch`, `astream`) with `BatchReport` (OOV reduction, slang replacements, PII count, average code-switch index, throughput).
- **Zero-Dependency MCP Server (`indoslang-mcp`)**: JSON-RPC 2.0 over stdio server exposing 5 tools (`normalize_indonesian_text`, `analyze_indonesian_affect`, `extract_live_commerce_signals`, `clean_asr_transcript`, `evaluate_batch_quality`) plus root [`SKILL.md`](SKILL.md).
- **Optional FastAPI Microservice (`indoslang[api]`)**: `indoslang serve` exposing `/health`, `/v1/normalize`, `/v1/batch`, `/v1/live-commerce/extract`, and `/v1/transcript/clean`.
- **Zero-Pandas Core (from v2.0.0)**: core dependencies are only `ahocorasick-rs`, `regex`, and `platformdirs`; optional extras for `[pandas]`, `[polars]`, `[sklearn]`, `[api]`, and `[all]`.
- **Rich Linguistic Analysis (from v1.1–v1.2)**: 1,169 schema-validated anti-chaining dictionary entries, informal `-in`/`nge-` morphology (`MorphologyNormalizer`), negation scope / laughter / sarcasm signals (`AffectiveFeatures`), and `ID`/`EN`/`SLANG` code-switching (`CodeSwitchAnalyzer`).

---

## v3.0.0 Architecture

```mermaid
flowchart LR
    A[Raw Text] --> H1[Hook: pre_clean]
    H1 --> B[TextCleaner &amp; Hardened PIIMasker]
    B --> C[TokenProtector]
    C --> D[Pre-Norm Affective &amp; Laughter Extractor]
    D --> E[Case Fold &amp; LeetspeakDecoder]
    E --> F[DeElongator &amp; ReduplicationResolver]
    F --> H2[Hook: pre_lexicon]
    H2 --> G[Aho-Corasick Lexicon + DisambiguatorBackend]
    G --> H3[Hook: post_lexicon]
    H3 --> M[Morphology &amp; Deduplication]
    M --> P[Emoji, Punctuation &amp; Restore]
    P --> H4[Hook: post_restore]
    H4 --> O[NormalizedDoc + Post-Norm Negation/Sarcasm + Span TraceStep]
```

---

## Quickstart

### Installation

```bash
pip install indoslang-nlp                  # lightweight core (zero pandas)
pip install "indoslang-nlp[api]"           # + FastAPI & Uvicorn microservice
pip install "indoslang-nlp[pandas,polars]" # + dataframe helpers
pip install "indoslang-nlp[all]"           # everything
```

### Python API

```python
from indoslang import IndoNormalizer, IndoPipeline

# 1. Domain preset with statistical n-gram disambiguator
norm = IndoNormalizer.from_preset("social_media", disambiguator="ngram")
doc = norm.process("panjang 120 cm, tapi aku cm punya satu bgt bangeeet! 😡 wkwk", trace=True)
print(doc.text)
print(doc.features["sarcasm_score"], doc.features["laughter_count"])
print(doc.to_json(indent=2))

# 2. Custom lexicon & fluent hooks
norm_custom = (
    IndoNormalizer(custom_lexicon={"capg": "Cap Gajah"})
    .register_hook("post_restore", lambda s: s.strip())
)

# 3. Code-switching analysis (ID / EN / SLANG / PROTECTED)
cs = norm.analyze_code_switching("gw suka content creator dengan vibes bagus")
print(cs.id_ratio, cs.en_ratio, cs.slang_ratio, cs.code_switch_index)

# 4. Unified batch pipeline with OOV & throughput telemetry
pipe = IndoPipeline(preset="llm_clean")
docs, report = pipe.run_batch(["gw mager bgt", "produknya bgs dan promo gratis ongkir"])
print(report.to_json(indent=2))
```

---

## Domain Presets

| Preset | `ambiguity_mode` | `mask_pii` | `extract_features` | `normalize_morphology` | `deduplicate_words` | `emoji` |
|---|---|---|---|---|---|---|
| `social_media` | `context_aware` | `True` | `True` | `False` | `True` | `ignore` |
| `live_commerce` | `context_aware` | `False` | `False` | `True` | `True` | `remove` |
| `sentiment` | `context_aware` | `True` | `True` | `False` | `False` | `demojize` |
| `llm_clean` | `context_aware` | `True` | `False` | `True` | `True` | `remove` |
| `strict_baku` | `aggressive` | `True` | `False` | `True` | `True` | `remove` |

---

## MCP Server &amp; FastAPI Microservice

### MCP Server (`indoslang-mcp`)

```json
{
  "mcpServers": {
    "indoslang": {
      "command": "indoslang-mcp"
    }
  }
}
```

### CLI &amp; FastAPI

```bash
# CLI (CSV/TSV via stdlib csv, JSONL, TXT)
indoslang normalize -i raw.csv -o clean.csv --preset social_media
indoslang normalize -i raw.jsonl -o clean.jsonl --preset llm_clean
indoslang analyze --text "tidak bagus banget sih 😡 wkwk" --preset sentiment
indoslang extract-signals --text "promo gratis ongkir buruan checkout sekarang" --brands "Cap Gajah"
indoslang clean-transcript -i host.txt -o cleaned.txt --stats-json stats.json

# Optional FastAPI HTTP service
indoslang serve --host 127.0.0.1 --port 8080 --preset social_media
```

---

## Benchmarks &amp; Verification

Measured directly on **Windows 11, Python 3.13.7 (CPython)**, commit `v3.0.0`:

### 200-Case Stratified Gold Evaluation ([`benchmarks/gold_standard_eval.py`](benchmarks/gold_standard_eval.py))

| Mode | Exact Match | 95% Wilson CI | Token Acc | `context_protected` | `v3_extended` |
|---|---|---|---|---|---|
| `conservative` | 115 / 200 (**57.5%**) | 50.6%–64.1% | 81.1% | 15 / 25 (60.0%) | 24 / 50 (48.0%) |
| `context_aware (rule)` | 137 / 200 (**68.5%**) | 61.8%–74.5% | **88.1%** | **23 / 25 (92.0%)** | **38 / 50 (76.0%)** |
| `context_aware (ngram)` | 137 / 200 (**68.5%**) | 61.8%–74.5% | **88.1%** | **23 / 25 (92.0%)** | **38 / 50 (76.0%)** |

> All evaluations are unadjusted against exact dictionary outputs so gaps in colloquial/regional glosses remain transparently visible.

### Speed &amp; Throughput ([`benchmarks/benchmark_speed.py`](benchmarks/benchmark_speed.py))

- Dataset: **20,000 sentences** (2,000 warm-up, 5 measured runs)
- Median Execution Time: **1.2574 s**
- Median Throughput: **15,905.8 sentences/sec**
- Average Latency: **0.0629 ms/sentence**

### Quality Gates

- `ruff check indoslang tests` — All checks passed
- `mypy indoslang` — Success (24 source files)
- `pytest` — **104 passed** (including Hypothesis idempotency, dictionary JSON schema &amp; anti-chaining, MCP stdio protocol, and FastAPI endpoints)

---

## Migration Guide (v1 → v2 → v3)

| Version | Change | Action |
|---|---|---|
| **v1.x → v2.0.0** | `pandas` removed from core dependencies | Install `indoslang-nlp[pandas]` if your code imports pandas; CLI CSV/TSV works with stdlib `csv`. |
| **v1.x → v2.0.0** | `TraceStep` adds `start`, `end`, `confidence` | Safe default values provided (`-1`, `-1`, `1.0`). |
| **v2.x → v3.0.0** | Disambiguation extracted to `indoslang.disambiguator` | Use `disambiguator="rule" \| "ngram"` or pass a `DisambiguatorBackend` instance. |

---

## Documentation &amp; Citation

- [CHANGELOG.md](CHANGELOG.md) · [SKILL.md](SKILL.md) · [CITATION.cff](CITATION.cff)
- [docs/user_guide.md](docs/user_guide.md) · [docs/api_reference.md](docs/api_reference.md)
- License: [MIT](LICENSE)
