import pytest

pytest.importorskip("opencc")

from subtitledock.simplified import to_simplified


def test_converts_traditional_to_simplified():
    assert to_simplified("你別走啊，這是漢字測試") == "你别走啊，这是汉字测试"


def test_keeps_simplified_and_ascii_unchanged():
    text = "这是简体，123 ABC。"
    assert to_simplified(text) == text


def test_empty_text():
    assert to_simplified("") == ""
