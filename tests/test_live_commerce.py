"""Tests for Indonesian live-commerce normalization, signal extraction, and transcript cleaning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from indoslang import (
    IndoNormalizer,
    LiveCommerceExtractor,
    TranscriptCleaner,
)
from indoslang.cli import main as cli_main


@pytest.fixture
def normalizer() -> IndoNormalizer:
    return IndoNormalizer()


def test_live_commerce_lexicon_normalization(normalizer: IndoNormalizer) -> None:
    cases = [
        ("kak co skrg ya!", "kakak checkout sekarang ya!"),
        ("barangnya ori bgt, no kw!", "barangnya original banget, bukan tiruan!"),
        ("gercep klik keranjang kuning kak", "gerak cepat klik keranjang belanja kakak"),
        ("ada gratis ongkir dan cod juga", "ada gratis ongkos kirim dan bayar di tempat juga"),
        ("rekomen bgt buat fyp", "rekomendasi banget buat masuk beranda"),
        ("spil etls 3 dong mimin", "tunjukkan etalase 3 dong admin"),
        ("vcr disc 50% lagi flashsale", "voucher diskon 50% lagi flash sale"),
        ("paket bandling bogo murmer", "paket bundling beli satu gratis satu murah meriah"),
    ]
    for raw, expected in cases:
        out = normalizer.normalize(raw)
        assert out == expected, f"Failed for '{raw}': got '{out}', expected '{expected}'"
        assert normalizer.normalize(out) == out, f"Not idempotent for '{raw}'"


def test_indoglish_live_commerce_translation() -> None:
    norm = IndoNormalizer(translate_indoglish=True)
    assert norm.normalize("worth it banget") == "sepadan banget"
    assert norm.normalize("produk bestseller lagi restock") == "produk terlaris lagi stok ulang"


def test_elongation_live_commerce_tokens(normalizer: IndoNormalizer) -> None:
    # De-elongator reduces gacoooor -> gacor and baguuusss -> bagus
    de_gacor, was_elong_gacor = normalizer.de_elongator.de_elongate_token("gacoooor")
    assert de_gacor == "gacor"
    assert was_elong_gacor is True

    de_bagus, was_elong_bagus = normalizer.de_elongator.de_elongate_token("baguuusss")
    assert de_bagus == "bagus"
    assert was_elong_bagus is True

    # Full pipeline normalizes elongated live-commerce praise cleanly while preserving punctuation
    assert normalizer.normalize("produknya baguuusss bgt!") == "produknya bagus banget!"
    assert normalizer.normalize("promo hari ini gacoooor!") == "promo hari ini sangat bagus!"


def test_negation_preservation_in_live_commerce(normalizer: IndoNormalizer) -> None:
    assert normalizer.normalize("tidak ori, jangan co!") == "tidak original, jangan checkout!"
    assert normalizer.normalize("bukan kw kak, gk zonk") == "bukan tiruan kakak, tidak kosong"
    assert normalizer.normalize("ngga rekomen bgt") == "tidak rekomendasi banget"


def test_selling_script_extractor_all_signals() -> None:
    script = (
        "Halo kak! Ini serum NuraGlow etalase 1, manfaatnya mencerahkan wajah dan sudah BPOM. "
        "Khusus live malam ini ada flash sale diskon 40%, voucher tambahan, dan gratis ongkir! "
        "Stok terbatas tinggal 5 pcs, sebentar lagi habis! "
        "Yuk gercep klik keranjang kuning dan co skrg!"
    )
    extractor = LiveCommerceExtractor(known_brands=["NuraGlow", "KilaSkin"])
    result = extractor.extract(script)

    assert len(result.benefits) >= 2
    assert any("mencerahkan" in b or "manfaatnya" in b for b in result.benefits)
    assert any("bpom" in b for b in result.benefits)

    assert result.has_promo is True
    assert any("diskon 40%" in p for p in result.promos)
    assert any("flash sale" in p for p in result.promos)
    assert any("gratis ongkos kirim" in p for p in result.promos)

    assert len(result.ctas) >= 2
    assert any("checkout sekarang" in c for c in result.ctas)
    assert any("keranjang belanja" in c for c in result.ctas)

    assert result.has_urgency is True
    assert any("stok terbatas" in u or "tinggal 5 pcs" in u for u in result.urgency_cues)

    assert "NuraGlow" in result.brand_mentions
    assert any("etalase 1" in b for b in result.brand_mentions)
    assert result.script_score == 1.0
    assert result.cta_density > 0.0

    as_dict = result.to_dict()
    assert as_dict["script_score"] == 1.0
    assert any(s["metadata"].get("discount_pct") == 40 for s in as_dict["signals"])


def test_selling_script_extractor_empty_and_batch() -> None:
    extractor = LiveCommerceExtractor()
    empty = extractor.extract("")
    assert empty.script_score == 0.0
    assert empty.has_promo is False
    assert empty.has_urgency is False

    batch = extractor.extract_batch(["Cek etalase 2 sekarang!", "Produk tahan lama dan halal MUI."])
    assert len(batch) == 2
    assert len(batch[0].ctas) >= 1
    assert len(batch[1].benefits) >= 1


def test_transcript_cleaner_batch_and_stream() -> None:
    raw_segments = [
        "[00:00:05] Host: Eee halo kak kak kak selamat datang di live malam ini!",
        "[00:00:10] Host: Emmm produknya baguuusss bgt, ori dan tahan lama.",
        "[00:00:15] Host: Emmm produknya baguuusss bgt, ori dan tahan lama.",
        "[00:00:22] Host: Anu yuk co skrg mumpung gratis ongkir!",
        "[00:00:25] Host:   ",
    ]
    cleaner = TranscriptCleaner()
    cleaned, stats = cleaner.clean_batch(raw_segments)

    assert stats.segments_processed == 5
    assert stats.segments_kept == 3
    assert stats.duplicate_segments_removed == 1
    assert stats.filler_removals >= 4
    assert stats.tokens_saved > 0
    assert stats.token_savings_pct > 0.0
    assert cleaned[0] == "halo kakak selamat datang di live malam ini!"
    assert cleaned[1] == "produknya bagus banget, original dan tahan lama."
    assert cleaned[2] == "yuk checkout sekarang mumpung gratis ongkos kirim!"

    streamed = list(cleaner.clean_stream(raw_segments))
    assert streamed == cleaned


def test_cli_extract_signals_and_clean_transcript(tmp_path: Path) -> None:
    out_sig = tmp_path / "signals.json"
    rc = cli_main([
        "extract-signals",
        "--text",
        "Diskon 30% NuraGlow etalase 2! Stok terbatas, klik keranjang kuning dan co skrg!",
        "--brands",
        "NuraGlow",
        "--output",
        str(out_sig),
    ])
    assert rc == 0
    sig_data = json.loads(out_sig.read_text(encoding="utf-8"))
    assert sig_data["has_promo"] is True
    assert sig_data["has_urgency"] is True
    assert "NuraGlow" in sig_data["brand_mentions"]

    raw_file = tmp_path / "transcript.txt"
    cleaned_file = tmp_path / "cleaned.txt"
    stats_file = tmp_path / "stats.json"
    raw_file.write_text(
        "[00:01] Host: Eee halo kak co skrg ya!\n"
        "[00:05] Host: Eee halo kak co skrg ya!\n",
        encoding="utf-8",
    )
    rc2 = cli_main([
        "clean-transcript",
        "--input",
        str(raw_file),
        "--output",
        str(cleaned_file),
        "--stats-json",
        str(stats_file),
    ])
    assert rc2 == 0
    assert cleaned_file.read_text(encoding="utf-8").strip() == "halo kakak checkout sekarang ya!"
    stats_data = json.loads(stats_file.read_text(encoding="utf-8"))
    assert stats_data["duplicate_segments_removed"] == 1
    assert stats_data["tokens_saved"] > 0


def test_brand_names_protected_from_slang_homographs() -> None:
    """Brands containing slang homographs (e.g. 'Cap ...') must not be rewritten."""
    cleaner = TranscriptCleaner(known_brands=["Cap Nusantara"])
    cleaned, _ = cleaner.clean_segment("Ayo kak gercep co skrg Cap Nusantara diskon 50%!")
    assert "Cap Nusantara" in cleaned
    assert "kebohongan" not in cleaned.lower()

    extractor = LiveCommerceExtractor(known_brands=["Cap Nusantara"])
    analysis = extractor.extract("Ayo kak gercep co skrg Cap Nusantara diskon 50%!")
    assert "Cap Nusantara" in analysis.normalized_text
    assert "Cap Nusantara" in analysis.brand_mentions
    assert analysis.has_promo is True


def test_asr_phonetic_live_commerce_cleanup() -> None:
    raw = (
        "Kali anteng ini turun turun turunin harga, Tingle di komen-komen aja. "
        "tercapin kalian langsung paymentay menin aja sekarang juga. "
        "GERCAP GERCAPIN KALIAN PEMENAY MANIN SEKARANG JUGA JANGAN TUNGGULA MALAMA. "
        "promo flechialnya berakhir, U-bole-bole banget bunda onti-onti. Terima kasih telah menonton."
    )
    cleaner = TranscriptCleaner(preserve_slang=True, known_brands=["Cap Nusantara"])
    cleaned, _ = cleaner.clean_segment(raw)
    assert "kalian tinggal" in cleaned.lower()
    assert "tinggal di komen-komen" in cleaned.lower()
    assert "gercepin" in cleaned.lower()
    assert "payment-payment-in" in cleaned.lower()
    assert "tunggu lama-lama" in cleaned.lower()
    assert "flash salenya" in cleaned.lower()
    assert "boleh-boleh" in cleaned.lower()
    assert "aunty-aunty" in cleaned.lower()
    assert "menonton" not in cleaned.lower()
    assert "GERCAP" not in cleaned
    assert "TUNGGULA" not in cleaned
