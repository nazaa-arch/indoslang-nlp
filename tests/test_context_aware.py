"""Unit tests for genuine context-aware disambiguation and deduplication."""

from indoslang import IndoNormalizer
from indoslang.lexicon import LexiconMatcher


def test_context_aware_cm_unit_vs_slang():
    matcher = LexiconMatcher(ambiguity_mode="context_aware")
    assert matcher.replace("panjang kayu 5 cm") == "panjang kayu 5 cm"
    assert matcher.replace("jarak rumahnya 12.5 cm di peta") == "jarak rumahnya 12.5 cm di peta"
    assert matcher.replace("aku cm punya satu") == "aku cuma punya satu"
    assert matcher.replace("cm kamu yang mengerti") == "cuma kamu yang mengerti"


def test_context_aware_ml_unit_vs_game():
    matcher = LexiconMatcher(ambiguity_mode="context_aware")
    assert matcher.replace("isi botol serum 30 ml") == "isi botol serum 30 ml"
    assert matcher.replace("yuk mabar ml bareng rank") == "yuk main bareng mobile legends bareng rank"


def test_context_aware_pp_profile_vs_roundtrip():
    matcher = LexiconMatcher(ambiguity_mode="context_aware")
    assert matcher.replace("ganti pp whatsapp baru") == "ganti profile picture whatsapp baru"
    assert matcher.replace("tiket pp jakarta bandung murah") == "tiket pulang pergi jakarta bandung murah"


def test_context_aware_sma_school_vs_colloquial():
    matcher = LexiconMatcher(ambiguity_mode="context_aware")
    assert matcher.replace("anak sma kelas ipa") == "anak sekolah menengah atas kelas ipa"
    assert matcher.replace("pergi sma kamu nanti") == "pergi sama kamu nanti"


def test_context_aware_sm_social_media_vs_sama():
    matcher = LexiconMatcher(ambiguity_mode="context_aware")
    assert matcher.replace("admin akun sm marketing") == "admin akun social media marketing"
    assert matcher.replace("jalan sm dia ke mall") == "jalan sama dia ke mall"


def test_context_aware_dr_title_vs_dari():
    norm = IndoNormalizer(ambiguity_mode="context_aware")
    assert norm.normalize("jadwal dr. andi di klinik") == "jadwal dr. andi di klinik"
    assert norm.normalize("baru pulang dr kantor tadi") == "baru pulang dari kantor tadi"


def test_context_aware_lg_brand_vs_lagi():
    norm = IndoNormalizer(ambiguity_mode="context_aware")
    assert norm.normalize("monitor lg ultragear bagus") == "monitor lg ultragear bagus"
    assert norm.normalize("aku lg makan siang") == "aku lagi makan siang"


def test_context_aware_abstains_without_context():
    matcher = LexiconMatcher(ambiguity_mode="context_aware")
    assert matcher.replace("cm") == "cm"
    assert matcher.replace("pp") == "pp"


def test_deduplicate_words_option():
    norm_off = IndoNormalizer(deduplicate_words=False)
    norm_on = IndoNormalizer(deduplicate_words=True)

    assert norm_off.normalize("produknya bgs bgt bangeeet") == "produknya bagus banget banget"
    assert norm_on.normalize("produknya bgs bgt bangeeet") == "produknya bagus banget"
    # Hyphenated reduplication must be preserved
    assert norm_on.normalize("buku2 dan temen2nya") == "buku-buku dan teman-temannya"
    assert norm_off.config_hash != norm_on.config_hash


def test_v1_1_expanded_lexicon_entries():
    norm = IndoNormalizer(ambiguity_mode="context_aware")
    assert "tanda bahaya" in norm.normalize("dia redflag bgt")
    assert "segera checkout" in norm.normalize("buruan co ya")
    assert "nomor resi pengiriman" in norm.normalize("minta resi dong")
    assert "sepuluh ribu" in norm.normalize("harga ceban")
