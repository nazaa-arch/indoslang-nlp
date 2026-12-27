"""Zero-dependency JSON-RPC 2.0 over stdio MCP Server for IndoSlang-NLP (`indoslang-mcp`).

Exposes 5 tools to AI coding assistants and agent hosts:
  1. `normalize_indonesian_text`
  2. `analyze_indonesian_affect`
  3. `extract_live_commerce_signals`
  4. `clean_asr_transcript`
  5. `evaluate_batch_quality`
"""

from __future__ import annotations

import json
import sys
from typing import Any

from indoslang._version import __version__
from indoslang.config import PRESETS
from indoslang.live_commerce import LiveCommerceExtractor, TranscriptCleaner
from indoslang.normalizer import IndoNormalizer
from indoslang.pipeline import IndoPipeline

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "normalize_indonesian_text",
        "description": "Normalize noisy Indonesian social media slang, abbreviations, elongation, leetspeak, reduplication, and PII.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Raw Indonesian text"},
                "preset": {"type": "string", "enum": sorted(PRESETS.keys())},
                "ambiguity_mode": {"type": "string", "enum": ["conservative", "aggressive", "context_aware"]},
                "extract_features": {"type": "boolean", "default": False},
                "trace": {"type": "boolean", "default": False},
                "mask_pii": {"type": "boolean", "default": True},
            },
            "required": ["text"],
        },
    },
    {
        "name": "analyze_indonesian_affect",
        "description": "Analyze affective signals (caps ratio, emoticons, laughter, negation scope, intensifiers, sarcasm score) and ID/EN/SLANG code-switching.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Raw Indonesian text"},
                "ambiguity_mode": {"type": "string", "enum": ["conservative", "aggressive", "context_aware"], "default": "context_aware"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "extract_live_commerce_signals",
        "description": "Extract Indonesian live-commerce selling script signals (benefits, promos, CTAs, urgency cues, brand mentions, script_score).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Live-commerce selling script or host transcript"},
                "known_brands": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["text"],
        },
    },
    {
        "name": "clean_asr_transcript",
        "description": "Clean raw Indonesian ASR live-commerce/meeting transcript lines and return LLM token savings stats.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "segments": {"type": "array", "items": {"type": "string"}},
                "mask_pii": {"type": "boolean", "default": True},
                "known_brands": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["segments"],
        },
    },
    {
        "name": "evaluate_batch_quality",
        "description": "Run IndoPipeline on a batch of Indonesian texts and return BatchReport telemetry (OOV reduction, slang replacements, PII count, throughput).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "texts": {"type": "array", "items": {"type": "string"}},
                "preset": {"type": "string", "enum": sorted(PRESETS.keys()), "default": "social_media"},
                "include_docs": {"type": "boolean", "default": False},
            },
            "required": ["texts"],
        },
    },
]


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "normalize_indonesian_text":
        text = str(args.get("text", ""))
        preset = args.get("preset")
        if preset:
            norm = IndoNormalizer.from_preset(
                str(preset),
                mask_pii=bool(args.get("mask_pii", True)),
                extract_features=bool(args.get("extract_features", False)),
            )
        else:
            norm = IndoNormalizer(
                ambiguity_mode=str(args.get("ambiguity_mode", "context_aware")),
                mask_pii=bool(args.get("mask_pii", True)),
                extract_features=bool(args.get("extract_features", False)),
            )
        doc = norm.process(text, trace=bool(args.get("trace", False)))
        return doc.to_dict()

    if name == "analyze_indonesian_affect":
        text = str(args.get("text", ""))
        norm = IndoNormalizer(
            ambiguity_mode=str(args.get("ambiguity_mode", "context_aware")),
            extract_features=True,
        )
        doc = norm.process(text, trace=False)
        cs = norm.analyze_code_switching(text)
        return {
            "normalized_text": doc.text,
            "features": doc.features,
            "code_switching": cs.to_dict(),
        }

    if name == "extract_live_commerce_signals":
        text = str(args.get("text", ""))
        brands = [str(b) for b in (args.get("known_brands") or [])]
        extractor = LiveCommerceExtractor(known_brands=brands)
        return extractor.extract(text).to_dict()

    if name == "clean_asr_transcript":
        segments = [str(s) for s in (args.get("segments") or [])]
        brands = [str(b) for b in (args.get("known_brands") or [])]
        cleaner = TranscriptCleaner(
            normalizer=IndoNormalizer(mask_pii=bool(args.get("mask_pii", True))),
            known_brands=brands,
        )
        cleaned, stats = cleaner.clean_batch(segments)
        return {"cleaned_segments": cleaned, "stats": stats.to_dict()}

    if name == "evaluate_batch_quality":
        texts = [str(t) for t in (args.get("texts") or [])]
        preset = str(args.get("preset", "social_media"))
        include_docs = bool(args.get("include_docs", False))
        pipe = IndoPipeline(preset=preset)
        docs, report = pipe.run_batch(texts, include_docs=include_docs)
        result: dict[str, Any] = {"report": report.to_dict()}
        if include_docs:
            result["docs"] = [d.to_dict() for d in docs]
        return result

    raise KeyError(f"Unknown tool: {name}")


def handle_request(request: dict[str, Any]) -> dict[str, Any] | None:
    """Handle a single JSON-RPC 2.0 MCP message. Returns response dict or None for notifications."""
    req_id = request.get("id")
    method = request.get("method", "")
    params = request.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "indoslang-mcp", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        tool_args = params.get("arguments") or {}
        try:
            payload = _call_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    """Run the JSON-RPC 2.0 MCP server over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
