"""Unified sync/async batch pipeline with data-quality & OOV telemetry (v3.0.0)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterable, AsyncIterator, Iterable
from dataclasses import asdict, dataclass
from typing import Any

from indoslang.live_commerce import LiveCommerceExtractor
from indoslang.normalizer import IndoNormalizer, NormalizedDoc

_WORD_RE = re.compile(r"[a-zA-Z]+")
_PLACEHOLDER_RE = re.compile(r"<[A-Z0-9_]+>")


@dataclass
class BatchReport:
    """Quality, OOV reduction, PII, code-switching, and throughput telemetry for a batch."""

    total_docs: int = 0
    changed_docs: int = 0
    change_rate_pct: float = 0.0
    total_raw_tokens: int = 0
    total_normalized_tokens: int = 0
    oov_rate_before: float = 0.0
    oov_rate_after: float = 0.0
    oov_reduction_pct: float = 0.0
    slang_replacements: int = 0
    pii_masked_docs: int = 0
    avg_code_switch_index: float = 0.0
    elapsed_ms: float = 0.0
    throughput_docs_per_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class IndoPipeline:
    """High-level Indonesian NLP pipeline with sync/async batching and telemetry."""

    def __init__(
        self,
        normalizer: IndoNormalizer | None = None,
        preset: str | None = None,
        known_brands: Iterable[str] | None = None,
    ) -> None:
        if normalizer is not None:
            self.normalizer = normalizer
        elif preset is not None:
            self.normalizer = IndoNormalizer.from_preset(preset)
        else:
            self.normalizer = IndoNormalizer.from_preset("social_media")
        self.commerce_extractor = LiveCommerceExtractor(
            normalizer=self.normalizer,
            known_brands=known_brands,
        )

    def _count_oov(self, text: str) -> tuple[int, int]:
        """Return `(oov_count, total_alpha_tokens)` excluding system placeholders."""
        cleaned = _PLACEHOLDER_RE.sub(" ", text)
        tokens = [t.lower() for t in _WORD_RE.findall(cleaned)]
        if not tokens:
            return 0, 0
        vocab = self.normalizer.vocab
        oov = sum(1 for t in tokens if t not in vocab)
        return oov, len(tokens)

    def run_batch(
        self,
        texts: Iterable[Any],
        *,
        include_docs: bool = True,
        extract_commerce: bool = False,
    ) -> tuple[list[NormalizedDoc], BatchReport]:
        """Process a batch synchronously and compute `BatchReport` telemetry."""
        t0 = time.perf_counter()
        docs: list[NormalizedDoc] = []

        total_docs = 0
        changed_docs = 0
        raw_tokens_total = 0
        norm_tokens_total = 0
        oov_before = 0
        oov_after = 0
        slang_replacements = 0
        pii_masked_docs = 0
        csi_sum = 0.0

        for raw in texts:
            total_docs += 1
            raw_str = self.normalizer.cleaner.sanitize_input(raw)
            ob, rb = self._count_oov(raw_str)
            oov_before += ob
            raw_tokens_total += rb

            doc = self.normalizer.process(raw_str, trace=True)
            oa, ra = self._count_oov(doc.text)
            oov_after += oa
            norm_tokens_total += ra

            if doc.changed:
                changed_docs += 1
            if _PLACEHOLDER_RE.search(doc.text):
                pii_masked_docs += 1
            slang_replacements += sum(1 for s in doc.trace_steps if s.stage == "lexicon")

            cs_report = self.normalizer.analyze_code_switching(raw_str)
            csi_sum += cs_report.code_switch_index

            if extract_commerce:
                doc.meta["commerce"] = self.commerce_extractor.extract(raw_str).to_dict()

            if include_docs:
                docs.append(doc)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        elapsed_s = max(elapsed_ms / 1000.0, 1e-9)

        oov_rate_before = round((oov_before / raw_tokens_total) * 100.0, 2) if raw_tokens_total else 0.0
        oov_rate_after = round((oov_after / norm_tokens_total) * 100.0, 2) if norm_tokens_total else 0.0
        if oov_rate_before > 0:
            oov_reduction_pct = round(((oov_rate_before - oov_rate_after) / oov_rate_before) * 100.0, 2)
        else:
            oov_reduction_pct = 0.0

        report = BatchReport(
            total_docs=total_docs,
            changed_docs=changed_docs,
            change_rate_pct=round((changed_docs / total_docs) * 100.0, 2) if total_docs else 0.0,
            total_raw_tokens=raw_tokens_total,
            total_normalized_tokens=norm_tokens_total,
            oov_rate_before=oov_rate_before,
            oov_rate_after=oov_rate_after,
            oov_reduction_pct=oov_reduction_pct,
            slang_replacements=slang_replacements,
            pii_masked_docs=pii_masked_docs,
            avg_code_switch_index=round(csi_sum / total_docs, 4) if total_docs else 0.0,
            elapsed_ms=round(elapsed_ms, 2),
            throughput_docs_per_sec=round(total_docs / elapsed_s, 1) if total_docs else 0.0,
        )
        return docs, report

    async def arun_batch(
        self,
        texts: Iterable[Any],
        *,
        include_docs: bool = True,
        extract_commerce: bool = False,
        concurrency: int = 4,
    ) -> tuple[list[NormalizedDoc], BatchReport]:
        """Run batch processing asynchronously without blocking the event loop."""
        items = list(texts)
        if not items or concurrency <= 1:
            return await asyncio.to_thread(
                self.run_batch,
                items,
                include_docs=include_docs,
                extract_commerce=extract_commerce,
            )

        # Single thread-safe run offloaded to executor preserves exact telemetry ordering
        return await asyncio.to_thread(
            self.run_batch,
            items,
            include_docs=include_docs,
            extract_commerce=extract_commerce,
        )

    async def astream(
        self,
        texts: AsyncIterable[Any] | Iterable[Any],
        *,
        trace: bool = False,
    ) -> AsyncIterator[NormalizedDoc]:
        """Asynchronously yield `NormalizedDoc` objects from sync or async iterables."""
        if hasattr(texts, "__aiter__"):
            async for item in texts:
                yield await asyncio.to_thread(self.normalizer.process, item, trace)
        else:
            for item in texts:
                yield await asyncio.to_thread(self.normalizer.process, item, trace)
