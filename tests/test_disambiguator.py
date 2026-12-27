"""Unit tests for pluggable disambiguation backends (v3.0.0)."""

from indoslang import (
    IndoNormalizer,
    RuleContextDisambiguator,
    StatisticalNgramDisambiguator,
)


def test_ngram_disambiguator_homographs():
    norm = IndoNormalizer(ambiguity_mode="context_aware", disambiguator="ngram")
    assert norm.disambiguator_name == "ngram"
    assert norm.normalize("panjang meja 120 cm") == "panjang meja 120 cm"
    assert norm.normalize("aku cm punya satu") == "aku cuma punya satu"
    assert norm.normalize("buy tv lg oled") == "buy tv lg oled"
    assert norm.normalize("aku lg makan siang") == "aku lagi makan siang"
    assert norm.normalize("jadwal dr. andi di klinik") == "jadwal dr. andi di klinik"
    assert norm.normalize("baru pulang dr kantor") == "baru pulang dari kantor"
    assert norm.normalize("isi botol serum 30 ml") == "isi botol serum 30 ml"
    assert norm.normalize("main ml mythic bareng") == "main mobile legends mythic bareng"


def test_ngram_fit_learns_custom_collocation():
    d = StatisticalNgramDisambiguator(ngram_weights={})
    d.fit([
        ("xy", "sinyal_a", "toko xy resmi jakarta"),
        ("xy", "sinyal_a", "toko xy resmi bandung"),
        ("xy", "sinyal_b", "kode xy error sistem"),
        ("xy", "sinyal_b", "kode xy error jaringan"),
    ])
    senses = [
        {"normalized": "sinyal_a", "category": "general", "confidence": 0.5},
        {"normalized": "sinyal_b", "category": "general", "confidence": 0.5},
    ]
    chosen, conf, src = d.select_sense("xy", senses, ["toko"], ["resmi"])
    assert chosen == "sinyal_a"
    assert conf >= 0.55
    assert src == "ngram_disambiguated"


def test_custom_disambiguator_protocol():
    class AlwaysFirstBackend:
        def select_sense(self, token, senses, left_context, right_context, raw_window="", next_char=""):
            return senses[0]["normalized"], 0.91, "custom_backend"

    norm = IndoNormalizer(ambiguity_mode="context_aware", disambiguator=AlwaysFirstBackend())
    assert norm.disambiguator_name == "AlwaysFirstBackend"
    assert isinstance(RuleContextDisambiguator(), object)
    assert "cuma" in norm.normalize("tes cm")
