"""Unit tests for CodeSwitchAnalyzer and streaming APIs."""

from indoslang import CodeSwitchAnalyzer, IndoNormalizer


def test_code_switch_analysis_id_en_slang():
    norm = IndoNormalizer()
    report = norm.analyze_code_switching("gw literalnya suka content creator yang vibes bagus")
    assert report.total_lexical_tokens > 0
    assert report.en_count >= 2
    assert report.slang_count >= 1
    assert report.switch_points >= 1
    assert 0.0 <= report.code_switch_index <= 1.0


def test_code_switch_protected_and_empty():
    analyzer = CodeSwitchAnalyzer()
    assert analyzer.analyze("").total_lexical_tokens == 0
    rep = analyzer.analyze("hubungi <PHONE> via email")
    assert rep.protected_count == 1


def test_transform_and_process_stream():
    norm = IndoNormalizer()
    items = ["gw mager bgt", "produknya bgs"]
    streamed = list(norm.transform_stream(items))
    assert streamed == ["saya malas gerak banget", "produknya bagus"]
    docs = list(norm.process_stream(items))
    assert len(docs) == 2
    assert docs[0].text == streamed[0]
