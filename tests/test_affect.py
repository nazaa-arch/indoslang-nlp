"""Unit tests for AffectiveFeatureExtractor."""

from indoslang.affect import AffectiveFeatureExtractor


def test_caps_ratio():
    # All caps
    feat1 = AffectiveFeatureExtractor.extract_pre_normalization("PARAH BANGET")
    assert feat1.caps_ratio == 1.0

    # Half caps
    feat2 = AffectiveFeatureExtractor.extract_pre_normalization("Parah Banget")
    assert 0.1 < feat2.caps_ratio < 0.3

    # All lowercase
    feat3 = AffectiveFeatureExtractor.extract_pre_normalization("parah banget")
    assert feat3.caps_ratio == 0.0


def test_exclamation_and_question_counts():
    text = "APALAGI INI??? GAK MASUK AKAL!!!!"
    feat = AffectiveFeatureExtractor.extract_pre_normalization(text)
    assert feat.question_count == 3
    assert feat.exclamation_count == 4


def test_negative_emoticons():
    text = "sedih banget 😭 kecewa 😡"
    feat = AffectiveFeatureExtractor.extract_pre_normalization(text)
    assert feat.emoticon_negative_count == 2


def test_caps_ratio_ignores_protection_sentinels():
    # Protection sentinel \x02p_0\x03 contains lowercase 'p' and must not lower caps_ratio
    feat = AffectiveFeatureExtractor.extract_pre_normalization("PARAH \x02p_0\x03 BANGET")
    assert feat.caps_ratio == 1.0


def test_positive_emoticons_and_laughter():
    feat = AffectiveFeatureExtractor.extract_pre_normalization("keren banget 😍🔥 wkwkwk ngakak :)")
    assert feat.emoticon_positive_count >= 3
    assert feat.laughter_count == 2


def test_negation_scope_intensifier_and_sarcasm():
    pre = AffectiveFeatureExtractor.extract_pre_normalization("bagus banget sih 😡😡 wkwk")
    post = AffectiveFeatureExtractor.extract_post_normalization("tidak bagus banget sih 😡😡 wkwk", pre)
    assert post.negation_count == 1
    assert "tidak bagus banget" in post.negated_spans
    assert post.intensifier_count == 1
    assert post.sarcasm_score >= 0.55
