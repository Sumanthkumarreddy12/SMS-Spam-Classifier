"""Streamlit app tests: start-up, every page, manual detection, empty input, Clear button, all models."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import MODELS_DIR, ROOT_DIR

APP = str(ROOT_DIR / "app.py")
PAGES = ["🏠 Home", "🔍 Spam Detection", "📂 Bulk SMS Detection", "📊 Dataset Analytics",
         "🏆 Model Performance", "ℹ️ About Project"]
pytestmark = pytest.mark.skipif(not (MODELS_DIR / "naive_bayes.joblib").exists(), reason="models not trained yet")


def open_page(page):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_loads_without_errors(page):
    at = open_page(page)
    assert not at.exception
    assert not at.error


def test_no_winter_term_text_on_any_page():
    for page in PAGES:
        at = open_page(page)
        text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
        assert "winter" not in text.lower()


def _predict(at, message, model):
    at.text_area(key="sms_text").set_value(message).run()
    at.selectbox[0].set_value(model).run()
    [b for b in at.button if b.label == "Predict"][0].click().run()
    verdicts = [m.value for m in at.markdown if "DETECTED" in m.value]
    return "Spam" if verdicts and "SPAM DETECTED" in verdicts[0] else ("Ham" if verdicts else None)


@pytest.mark.parametrize("model", ["Multinomial Naive Bayes", "Logistic Regression", "Linear SVM"])
def test_manual_detection_with_every_model(model):
    at = open_page(PAGES[1])
    assert _predict(at, "Congratulations! You have won a free prize. Claim now.", model) == "Spam"
    assert _predict(at, "Hey, are you coming to college tomorrow?", model) == "Ham"


def test_empty_input_shows_warning_and_clear_button_empties_box():
    at = open_page(PAGES[1])
    assert _predict(at, "   ", "Linear SVM") is None
    assert any("empty" in w.value for w in at.warning)
    at.text_area(key="sms_text").set_value("some text").run()
    [b for b in at.button if b.label == "Clear"][0].click().run()
    assert at.text_area(key="sms_text").value == ""


def test_unknown_words_warning():
    at = open_page(PAGES[1])
    _predict(at, "@@@ ### !!! 😀😀", "Linear SVM")
    assert any("cannot judge it reliably" in w.value for w in at.warning)
