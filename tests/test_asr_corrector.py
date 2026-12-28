"""Unit tests and WER/CER benchmark for IndonesianLiveASRCorrector."""

from __future__ import annotations

from indoslang import (
    IndonesianLiveASRCorrector,
    compute_cer,
    compute_wer,
    indo_phonetic_key,
)


def test_indo_phonetic_key() -> None:
    assert indo_phonetic_key("khusak") == "kusak"
    assert indo_phonetic_key("flash sale") == "plas sale"
    assert indo_phonetic_key("flas sel") == "plas sel"
    assert indo_phonetic_key("Cap Gajah") == indo_phonetic_key("Cap Gaja")
    assert indo_phonetic_key("vocher") == indo_phonetic_key("faucer")


def test_unseen_fuzzy_phonetic_corrections() -> None:
    corrector = IndonesianLiveASRCorrector(known_brands=["Cap Gajah"])
    cases = [
        ("yuk cekaot sekarang", "checkout"),
        ("cek etalas 1 kak", "etalase"),
        ("lagi flas sel bunda", "flash sale"),
        ("klik keranjeng kuning", "keranjang kuning"),
        ("kembali ke herga normal", "harga normal"),
        ("minyak telon Cap Gaja", "Cap Gajah"),
    ]
    for raw, expected_sub in cases:
        res = corrector.correct(raw)
        assert expected_sub in res.corrected_text, (
            f"Expected '{expected_sub}' in '{res.corrected_text}' (raw='{raw}', traces={res.traces})"
        )
        assert len(res.traces) >= 1


def test_common_indonesian_words_not_corrupted() -> None:
    corrector = IndonesianLiveASRCorrector(known_brands=["Cap Gajah"])
    clean = "Sebelum harganya kembali ke angka 100 ribuan, aku bantu cek dulu ya bunda."
    res = corrector.correct(clean)
    assert res.corrected_text == clean
    assert res.traces == []


def test_studio1_real_samples_and_wer_reduction() -> None:
    corrector = IndonesianLiveASRCorrector(known_brands=["Cap Gajah"])

    # Real sample 1 (screenshot 1)
    raw_1 = (
        "Kali anteng ini turun turunin harga di atas berapa lagi tinggal di komen aja "
        "Kubantu turun turunin harganya bunda Aku bantu turun turun turunin harganya "
        "Kali antenggal di komen komen Tingle di komen-komen aja nanti aku bantu turun-turunin harganya ya seperti itu. "
        "Langsung aja yang baru bergabung, kalian gini. tercapin kalian langsung paymentay menin aja sekarang juga. "
        "GERCAP GERCAPIN KALIAN PEMENAY MANIN SEKARANG JUGA JANGAN TUNGGULA MALAMA"
    )
    ref_1 = (
        "kalian tinggal turun-turunin harga di atas berapa lagi tinggal di komen aja "
        "Kubantu turun-turunin harganya bunda Aku bantu turun-turunin harganya "
        "kalian tinggal di komen komen tinggal di komen-komen aja nanti aku bantu turun-turunin harganya ya seperti itu. "
        "Langsung aja yang baru bergabung, kalian gini. gercepin kalian langsung payment-payment-in aja sekarang juga. "
        "gercep gercepin kalian payment-payment-in sekarang juga jangan tunggu lama-lama"
    )
    out_1 = corrector.correct(raw_1)
    wer_before_1 = compute_wer(ref_1, raw_1)
    wer_after_1 = compute_wer(ref_1, out_1.corrected_text)
    cer_before_1 = compute_cer(ref_1, raw_1)
    cer_after_1 = compute_cer(ref_1, out_1.corrected_text)
    assert wer_after_1 < wer_before_1
    assert cer_after_1 < cer_before_1
    assert "kalian tinggal" in out_1.corrected_text.lower()
    assert "gercepin" in out_1.corrected_text.lower()
    assert "payment-payment-in" in out_1.corrected_text.lower()
    assert "tunggu lama-lama" in out_1.corrected_text.lower()
    assert "TUNGGULA" not in out_1.corrected_text

    # Real sample 2 (screenshot 2)
    raw_2 = (
        "Sebelum harganya kembali ke angka 100 ribuan. Juk, bunda langsung aja khusak. "
        "Ini kalian ga kyepin kalian pemenin ya? Kusaranin langsung aja kalian di garis campain, cek at-mangan. "
        "Kusaranin langsung aja kalian di garis campai-garis campai pemen-pemen daripada harganya kembali ke herga normal"
    )
    ref_2 = (
        "Sebelum harganya kembali ke angka 100 ribuan. yuk, bunda langsung aja checkout. "
        "Ini kalian gercepin kalian payment-in ya? Kusaranin langsung aja kalian di gercepin, checkout payment. "
        "Kusaranin langsung aja kalian di gercepin payment-payment daripada harganya kembali ke harga normal"
    )
    out_2 = corrector.correct(raw_2)
    wer_before_2 = compute_wer(ref_2, raw_2)
    wer_after_2 = compute_wer(ref_2, out_2.corrected_text)
    cer_before_2 = compute_cer(ref_2, raw_2)
    cer_after_2 = compute_cer(ref_2, out_2.corrected_text)
    assert wer_after_2 < wer_before_2
    assert cer_after_2 < cer_before_2
    assert "yuk, bunda langsung aja checkout." in out_2.corrected_text.lower()
    assert "gercepin" in out_2.corrected_text.lower()
    assert "payment-in" in out_2.corrected_text.lower()
    assert "payment-payment" in out_2.corrected_text.lower()
    assert "harga normal" in out_2.corrected_text.lower()
    assert "khusak" not in out_2.corrected_text.lower()
    assert "herga" not in out_2.corrected_text.lower()


def test_normal_sentences_are_not_changed() -> None:
    corrector = IndonesianLiveASRCorrector()
    normal_sentences = [
        "belanja di e-commerce pakai e-wallet",
        "cek e-KTP dan e-money",
        "bunga mawar di taman",
        "jangan lupa komen ya bunda, stok terbatas",
    ]
    for sentence in normal_sentences:
        result = corrector.correct(sentence)
        assert result.corrected_text == sentence


def test_short_words_at_end_of_caps_run_are_lowercased() -> None:
    corrector = IndonesianLiveASRCorrector()
    result = corrector.correct("PROMO MURAH MERIAH HARI INI")
    assert result.corrected_text == "promo murah meriah hari ini"
