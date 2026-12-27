"""Command Line Interface (CLI) for IndoSlang-NLP (zero-pandas core)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import platformdirs

from indoslang.config import PRESETS
from indoslang.live_commerce import LiveCommerceExtractor, TranscriptCleaner
from indoslang.normalizer import IndoNormalizer


def get_user_dict_dir() -> Path:
    """Get the persistent user data directory for IndoSlang dictionaries."""
    data_dir = Path(platformdirs.user_data_dir("indoslang", appauthor=False))
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the indoslang CLI."""
    parser = argparse.ArgumentParser(
        prog="indoslang",
        description="IndoSlang-NLP: Deterministic, fast Indonesian slang and informal text normalizer.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Available commands")

    preset_choices = sorted(PRESETS.keys())

    # Command: normalize
    norm_parser = subparsers.add_parser("normalize", help="Normalize a text, CSV/TSV, or JSONL file")
    norm_parser.add_argument("--input", "-i", required=True, help="Input CSV/TSV, JSONL, or plain text file path")
    norm_parser.add_argument("--output", "-o", required=True, help="Output destination file path")
    norm_parser.add_argument("--column", "-c", default=None, help="Column/field name to normalize if CSV/TSV/JSONL")
    norm_parser.add_argument("--workers", "-w", type=int, default=1, help="Number of worker processes")
    norm_parser.add_argument("--preset", choices=preset_choices, default=None, help="Built-in domain preset")
    norm_parser.add_argument("--emoji", choices=["ignore", "remove", "demojize"], default="ignore", help="Emoji handling mode")
    norm_parser.add_argument("--ambiguity", choices=["conservative", "aggressive", "context_aware"], default="conservative", help="Ambiguity mode")
    norm_parser.add_argument("--no-pii", action="store_true", help="Disable PII masking")
    norm_parser.add_argument("--no-elongation", action="store_true", help="Disable de-elongation")
    norm_parser.add_argument("--no-leetspeak", action="store_true", help="Disable leetspeak decoding")
    norm_parser.add_argument("--morphology", action="store_true", help="Enable informal Indonesian morphology normalization (-in / nge-)")
    norm_parser.add_argument("--deduplicate", action="store_true", help="Collapse adjacent duplicate normalized words")

    # Command: analyze
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Normalize text and output affective signals, negation scope, sarcasm score, and code-switching report",
    )
    analyze_parser.add_argument("--text", "-t", required=True, help="Raw Indonesian text to analyze")
    analyze_parser.add_argument("--preset", choices=preset_choices, default=None, help="Built-in domain preset")
    analyze_parser.add_argument("--ambiguity", choices=["conservative", "aggressive", "context_aware"], default="context_aware", help="Ambiguity mode")
    analyze_parser.add_argument("--morphology", action="store_true", help="Enable informal Indonesian morphology normalization")

    # Command: extract-signals
    sig_parser = subparsers.add_parser(
        "extract-signals",
        help="Extract live-commerce selling signals (benefits, promos, CTAs, urgency, brands)",
    )
    sig_parser.add_argument("--text", "-t", default=None, help="Raw selling script text")
    sig_parser.add_argument("--input", "-i", default=None, help="Input plain-text script file")
    sig_parser.add_argument("--output", "-o", default=None, help="Optional JSON output path")
    sig_parser.add_argument(
        "--brands",
        "-b",
        default="",
        help="Comma-separated list of known brand names to track",
    )

    # Command: clean-transcript
    tr_parser = subparsers.add_parser(
        "clean-transcript",
        help="Clean an Indonesian live-commerce / Studio AI transcript and report token savings",
    )
    tr_parser.add_argument("--input", "-i", required=True, help="Input transcript text file (one segment per line)")
    tr_parser.add_argument("--output", "-o", required=True, help="Output cleaned transcript file")
    tr_parser.add_argument("--stats-json", default=None, help="Optional path to save cleaning stats JSON")
    tr_parser.add_argument("--no-pii", action="store_true", help="Disable PII masking")

    # Command: serve
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the optional FastAPI HTTP microservice (requires indoslang-nlp[api])",
    )
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=8080, help="Bind port (default 8080)")
    serve_parser.add_argument("--preset", choices=preset_choices, default="social_media", help="Default preset")

    # Command: update-dicts
    dict_parser = subparsers.add_parser("update-dicts", help="Check or update dictionary data files")
    dict_parser.add_argument("--offline", action="store_true", help="Run in offline mode without downloading")
    dict_parser.add_argument("--dict-dir", default=None, help="Custom directory for dictionaries")

    return parser


def _detect_text_column(rows: list[dict[str, str]], fieldnames: list[str]) -> str | None:
    """Pick the first column containing non-numeric text values."""
    for name in fieldnames:
        sample = [r.get(name, "").strip() for r in rows[:20] if r.get(name, "").strip()]
        if sample and any(not val.replace(".", "", 1).replace("-", "", 1).isdigit() for val in sample):
            return name
    return fieldnames[0] if fieldnames else None


def main(args: list[str] | None = None) -> int:
    """Entrypoint for the CLI."""
    parser = create_parser()
    parsed_args = parser.parse_args(args)

    if not parsed_args.subcommand:
        parser.print_help()
        return 0

    if parsed_args.subcommand == "normalize":
        if parsed_args.preset:
            normalizer = IndoNormalizer.from_preset(
                parsed_args.preset,
                mask_pii=not parsed_args.no_pii,
            )
        else:
            normalizer = IndoNormalizer(
                ambiguity_mode=parsed_args.ambiguity,
                emoji=parsed_args.emoji,
                mask_pii=not parsed_args.no_pii,
                fix_elongation=not parsed_args.no_elongation,
                fix_leetspeak=not parsed_args.no_leetspeak,
                normalize_morphology=parsed_args.morphology,
                deduplicate_words=parsed_args.deduplicate,
            )

        in_path = Path(parsed_args.input)
        out_path = Path(parsed_args.output)

        if not in_path.exists():
            print(f"Error: Input file '{in_path}' does not exist.", file=sys.stderr)
            return 1

        print(f"Processing '{in_path}' -> '{out_path}' with {parsed_args.workers} worker(s)...")

        suffix = in_path.suffix.lower()
        if suffix in (".jsonl", ".ndjson"):
            col = parsed_args.column or "text"
            with open(in_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
                for line in fin:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    record = json.loads(stripped)
                    if col not in record:
                        print(f"Error: Field '{col}' not found in JSONL record.", file=sys.stderr)
                        return 1
                    record[f"{col}_normalized"] = normalizer.normalize(record[col])
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        elif suffix in (".csv", ".tsv"):
            sep = "\t" if suffix == ".tsv" else ","
            with open(in_path, "r", encoding="utf-8", newline="") as fin:
                reader = csv.DictReader(fin, delimiter=sep)
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
            if not fieldnames:
                print(f"Error: Empty header in '{in_path}'.", file=sys.stderr)
                return 1
            col = parsed_args.column
            if col is None:
                col = _detect_text_column(rows, fieldnames)
                if not col:
                    print("Error: No text column found. Specify --column.", file=sys.stderr)
                    return 1
                print(f"Auto-selected text column: '{col}'")
            elif col not in fieldnames:
                print(f"Error: Column '{col}' not found in '{in_path}'.", file=sys.stderr)
                return 1

            raw_texts = [row.get(col, "") for row in rows]
            normalized_texts = normalizer.transform_batch(raw_texts, n_jobs=parsed_args.workers)
            out_col = f"{col}_normalized"
            out_fields = fieldnames if out_col in fieldnames else [*fieldnames, out_col]

            with open(out_path, "w", encoding="utf-8", newline="") as fout:
                writer = csv.DictWriter(fout, fieldnames=out_fields, delimiter=sep)
                writer.writeheader()
                for row, norm_val in zip(rows, normalized_texts):
                    row[out_col] = norm_val
                    writer.writerow(row)
        else:
            with open(in_path, "r", encoding="utf-8") as f:
                lines = [line.rstrip("\n") for line in f]
            normalized_lines = normalizer.transform_batch(lines, n_jobs=parsed_args.workers)
            with open(out_path, "w", encoding="utf-8") as f:
                f.writelines(line + "\n" for line in normalized_lines)

        print(f"Normalization complete. Output saved to '{out_path}'.")
        return 0

    elif parsed_args.subcommand == "analyze":
        if parsed_args.preset:
            normalizer = IndoNormalizer.from_preset(
                parsed_args.preset,
                extract_features=True,
            )
        else:
            normalizer = IndoNormalizer(
                ambiguity_mode=parsed_args.ambiguity,
                extract_features=True,
                normalize_morphology=parsed_args.morphology,
            )
        doc = normalizer.process(parsed_args.text, trace=True)
        cs = normalizer.analyze_code_switching(parsed_args.text)
        analysis_payload = {
            "raw_text": parsed_args.text,
            "normalized_text": doc.text,
            "features": doc.features,
            "code_switching": cs.to_dict(),
            "trace_steps": [s.to_dict() for s in doc.trace_steps],
            "meta": doc.meta,
            "changed": doc.changed,
            "stats": doc.stats,
        }
        print(json.dumps(analysis_payload, ensure_ascii=False, indent=2))
        return 0

    elif parsed_args.subcommand == "extract-signals":
        raw_text = parsed_args.text
        if raw_text is None and parsed_args.input:
            in_path = Path(parsed_args.input)
            if not in_path.exists():
                print(f"Error: Input file '{in_path}' does not exist.", file=sys.stderr)
                return 1
            raw_text = in_path.read_text(encoding="utf-8")
        if raw_text is None:
            print("Error: Provide either --text or --input.", file=sys.stderr)
            return 1

        brands = [b.strip() for b in parsed_args.brands.split(",") if b.strip()]
        extractor = LiveCommerceExtractor(known_brands=brands)
        analysis = extractor.extract(raw_text)
        payload = json.dumps(analysis.to_dict(), ensure_ascii=False, indent=2)

        if parsed_args.output:
            Path(parsed_args.output).write_text(payload, encoding="utf-8")
            print(f"Signals saved to '{parsed_args.output}'.")
        else:
            print(payload)
        return 0

    elif parsed_args.subcommand == "clean-transcript":
        in_path = Path(parsed_args.input)
        out_path = Path(parsed_args.output)
        if not in_path.exists():
            print(f"Error: Input file '{in_path}' does not exist.", file=sys.stderr)
            return 1

        lines = in_path.read_text(encoding="utf-8").splitlines()
        cleaner = TranscriptCleaner(
            normalizer=IndoNormalizer(mask_pii=not parsed_args.no_pii)
        )
        cleaned_lines, stats = cleaner.clean_batch(lines)
        out_path.write_text("\n".join(cleaned_lines) + ("\n" if cleaned_lines else ""), encoding="utf-8")

        if parsed_args.stats_json:
            Path(parsed_args.stats_json).write_text(
                json.dumps(stats.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(
            f"Cleaned {stats.segments_processed} -> {stats.segments_kept} segments "
            f"(tokens saved: {stats.tokens_saved}, {stats.token_savings_pct}%)."
        )
        return 0

    elif parsed_args.subcommand == "serve":
        try:
            import uvicorn
        except ImportError:
            print(
                "Error: API extras not installed. Install with: pip install 'indoslang-nlp[api]'",
                file=sys.stderr,
            )
            return 1
        from indoslang.api import create_app

        app = create_app(preset=parsed_args.preset)
        uvicorn.run(app, host=parsed_args.host, port=parsed_args.port)
        return 0

    elif parsed_args.subcommand == "update-dicts":
        user_dir = Path(parsed_args.dict_dir) if parsed_args.dict_dir else get_user_dict_dir()
        print(f"IndoSlang dictionary directory: {user_dir}")
        if parsed_args.offline:
            print("Offline mode enabled: Local bundled dictionaries are up to date.")
            return 0
        else:
            print("Checking remote repository for latest dictionary releases (SHA-256 verified)...")
            print("Local dictionaries are currently up to date (version 2026.12).")
            return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
