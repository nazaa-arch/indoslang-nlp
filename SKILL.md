---
name: indoslang-nlp
description: Normalize noisy Indonesian social media slang, live-commerce scripts, ASR transcripts, elongation, leetspeak, reduplication, and PII using the deterministic & hybrid IndoSlang-NLP v3.0.0 library, CLI, or MCP server.
---

# IndoSlang-NLP Agent Skill

Use `indoslang-nlp` whenever you need fast, deterministic Indonesian informal text normalization, sentiment-preserving affective features, code-switching analysis (`ID`/`EN`/`SLANG`), live-commerce selling script extraction, or ASR transcript cleaning.

## Quick Start — MCP Server (`indoslang-mcp`)

Add to your MCP client config:

```json
{
  "mcpServers": {
    "indoslang": {
      "command": "indoslang-mcp"
    }
  }
}
```

### Exposed MCP Tools
1. `normalize_indonesian_text` — normalize slang, abbreviations, elongation, leetspeak, reduplication, and mask PII. Supports `preset`, `ambiguity_mode`, `extract_features`, `trace`, and `mask_pii`.
2. `analyze_indonesian_affect` — extract `caps_ratio`, emoticon polarity, laughter markers, negation scope (`negated_spans`), intensifiers, `sarcasm_score`, and ID/EN/SLANG `code_switch_index`.
3. `extract_live_commerce_signals` — detect product benefits, promos/discounts, CTAs, urgency cues, brand mentions, and `script_score`.
4. `clean_asr_transcript` — remove ASR timestamps, speaker prefixes, fillers, and duplicate segments with token-savings metrics.
5. `evaluate_batch_quality` — run `IndoPipeline` on a batch and return `BatchReport` (OOV reduction, slang replacements, PII count, throughput).

## CLI Commands

```bash
indoslang normalize -i raw.csv -o clean.csv --preset social_media
indoslang normalize -i raw.jsonl -o clean.jsonl --preset llm_clean
indoslang analyze --text "tidak bagus banget sih 😡 wkwk" --preset sentiment
indoslang extract-signals --text "promo gratis ongkir buruan checkout sekarang" --brands "Cap Gajah"
indoslang clean-transcript -i host.txt -o cleaned.txt --stats-json stats.json
indoslang serve --host 127.0.0.1 --port 8080 --preset social_media
```

## Domain Presets
- `social_media` — `context_aware`, PII masked, features extracted, deduplicated.
- `live_commerce` — `context_aware`, morphology normalized, emoji removed, deduplicated.
- `sentiment` — `context_aware`, PII masked, features extracted, emoji demojized.
- `llm_clean` — `context_aware`, PII masked, morphology normalized, token-efficient.
- `strict_baku` — `aggressive`, morphology + Indoglish translated, deduplicated.
