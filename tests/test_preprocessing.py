"""Unit tests for text cleaning. Run all tests with:  python -m pytest -v"""
from src.preprocessing import STOP_WORDS, clean_text, tokenize


def test_lowercase_and_spaces():
    assert clean_text("  HELLO    World  ") == "hello world"


def test_url_phone_money_are_kept_as_placeholders():
    cleaned = clean_text("Win £500! Call 09061701461 or visit www.win.com")
    assert "urltoken" in cleaned
    assert "phonetoken" in cleaned
    assert "currencytoken" in cleaned
    assert "numtoken" in cleaned


def test_html_codes_and_apostrophes():
    assert clean_text("I&lt;3 you, don't go") == "i numtoken you dont go"


def test_empty_and_none_input():
    assert clean_text("") == ""
    assert clean_text(None) == ""


def test_special_characters_only_become_empty():
    assert clean_text("@@@ ### !!! ***") == ""


def test_spam_signal_words_are_not_stop_words():
    for word in ["call", "free", "now", "please"]:
        assert word not in STOP_WORDS
    assert "the" in STOP_WORDS


def test_tokenize_removes_stop_words():
    assert tokenize("the prize is free") == ["prize", "free"]
