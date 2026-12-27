"""Unit tests for IndoPipeline and BatchReport (v3.0.0)."""

import asyncio
import json

from indoslang import BatchReport, IndoPipeline


def test_pipeline_run_batch_telemetry():
    pipe = IndoPipeline(preset="social_media")
    texts = [
        "gw mager bangeeet, wa 08123456789",
        "produknya bgs bgt dan promo gratis ongkir",
        "saya makan nasi di rumah",
    ]
    docs, report = pipe.run_batch(texts, extract_commerce=True)
    assert len(docs) == 3
    assert isinstance(report, BatchReport)
    assert report.total_docs == 3
    assert report.changed_docs >= 2
    assert report.pii_masked_docs == 1
    assert report.slang_replacements >= 2
    assert report.throughput_docs_per_sec > 0
    assert "commerce" in docs[1].meta

    parsed = json.loads(report.to_json())
    assert parsed["total_docs"] == 3


def test_pipeline_async_batch_and_stream():
    async def _run() -> None:
        pipe = IndoPipeline(preset="llm_clean")
        items = ["gw mager bgt", "produknya bgs bangeeet"]
        docs, report = await pipe.arun_batch(items)
        assert len(docs) == 2
        assert report.total_docs == 2

        streamed = [doc.text async for doc in pipe.astream(items)]
        assert streamed == [d.text for d in docs]

    asyncio.run(_run())
