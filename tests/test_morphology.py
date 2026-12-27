"""Unit tests for MorphologyNormalizer."""

from indoslang import IndoNormalizer, MorphologyNormalizer


def test_curated_in_and_nge_mappings():
    morph = MorphologyNormalizer()
    assert morph.normalize_text("tolong kirimin dan jelasin ya") == "tolong kirimkan dan jelaskan ya"
    assert morph.normalize_text("aku ngertiin kamu") == "aku mengerti kamu"
    assert morph.normalize_text("dia lagi ngecek dan ngepost") == "dia lagi mengecek dan mengunggah"


def test_morphology_idempotency():
    norm = IndoNormalizer(normalize_morphology=True)
    samples = [
        "tolong beliin kopi dan bantuin kerjain tugas",
        "aku ngeliat dia nyari barang",
        "selesaiin laporan terus kabarin",
    ]
    for s in samples:
        once = norm.normalize(s)
        twice = norm.normalize(once)
        assert once == twice


def test_morphology_opt_in_default_false():
    norm_off = IndoNormalizer()
    norm_on = IndoNormalizer(normalize_morphology=True)
    assert norm_off.normalize("tolong kirimin barang") == "tolong kirimin barang"
    assert norm_on.normalize("tolong kirimin barang") == "tolong kirimkan barang"
    assert norm_off.config_hash != norm_on.config_hash
