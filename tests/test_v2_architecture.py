"""Unit tests for IndoSlang-NLP v2.0.0 architecture upgrades."""

import json
import tempfile
from pathlib import Path

import pytest

from indoslang import PRESETS, IndoNormalizer, NormalizerConfig
from indoslang.cli import main
from indoslang.exceptions import ConfigurationError


def test_normalizer_config_immutable_and_serialization():
    cfg = NormalizerConfig(
        ambiguity_mode="context_aware",
        deduplicate_words=True,
        custom_lexicon=(("sba", "sba agency"),),
    )
    with pytest.raises(AttributeError):
        cfg.ambiguity_mode = "aggressive"  # type: ignore[misc]

    as_dict = cfg.to_dict()
    assert as_dict["custom_lexicon"] == {"sba": "sba agency"}
    rebuilt = NormalizerConfig.from_dict(as_dict)
    assert rebuilt.config_hash == cfg.config_hash

    with pytest.raises(ConfigurationError):
        NormalizerConfig(ambiguity_mode="invalid")


def test_all_presets_and_override():
    assert set(PRESETS.keys()) == {
        "social_media",
        "live_commerce",
        "sentiment",
        "llm_clean",
        "strict_baku",
    }
    for name in PRESETS:
        norm = IndoNormalizer.from_preset(name)
        assert isinstance(norm.normalize("gw mager bgt"), str)

    overridden = IndoNormalizer.from_preset("live_commerce", mask_pii=True)
    assert overridden.mask_pii is True
    assert overridden.normalize("wa 08123456789") == "whatsapp <PHONE>"

    with pytest.raises(ConfigurationError):
        IndoNormalizer.from_preset("unknown_preset")


def test_trace_step_offsets_and_normalized_doc_json():
    norm = IndoNormalizer(ambiguity_mode="context_aware")
    doc = norm.process("gw mager bgt", trace=True)
    assert doc.changed is True
    assert doc.stats["raw_chars"] == len("gw mager bgt")
    assert doc.stats["reduction_steps"] == len(doc.trace_steps)

    lex_steps = [s for s in doc.trace_steps if s.stage == "lexicon"]
    assert lex_steps
    assert lex_steps[0].start >= 0
    assert lex_steps[0].end > lex_steps[0].start
    assert 0.0 <= lex_steps[0].confidence <= 1.0

    parsed = json.loads(doc.to_json())
    assert parsed["text"] == doc.text
    assert parsed["changed"] is True
    assert "stats" in parsed


def test_custom_lexicon_and_hooks():
    norm = IndoNormalizer(custom_lexicon={"capg": "Cap Gajah"})
    norm.register_hook("pre_clean", lambda s: s.replace("[BRAND]", "capg"))
    norm.register_hook("post_restore", lambda s: f"{s}!")
    assert norm.normalize("promo [BRAND] bgt") == "promo Cap Gajah banget!"


def test_cli_stdlib_tsv_and_preset():
    with tempfile.TemporaryDirectory() as tmpdir:
        in_tsv = Path(tmpdir) / "data.tsv"
        out_tsv = Path(tmpdir) / "out.tsv"
        in_tsv.write_text("id\tkomentar\n1\tgw mager bgt bangeeet\n", encoding="utf-8")
        rc = main(["normalize", "-i", str(in_tsv), "-o", str(out_tsv), "--preset", "social_media"])
        assert rc == 0
        out_text = out_tsv.read_text(encoding="utf-8")
        assert "komentar_normalized" in out_text
        assert "saya malas gerak banget" in out_text


def test_polars_ext_lazy_import():
    pl = pytest.importorskip("polars")
    from indoslang.polars_ext import normalize_polars_df, normalize_polars_series

    s = pl.Series("text", ["gw mager bgt"])
    out_s = normalize_polars_series(s)
    assert out_s.to_list() == ["saya malas gerak banget"]

    df = pl.DataFrame({"text": ["produknya bgs"]})
    out_df = normalize_polars_df(df, "text")
    assert out_df["text_normalized"].to_list() == ["produknya bagus"]
