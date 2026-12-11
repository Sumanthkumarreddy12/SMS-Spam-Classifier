"""Tests for model loading and prediction (needs: python -m src.train)."""
import pytest

from src.config import MODELS_DIR
from src.predict import ModelNotFoundError, load_models, predict_all, validate_message

models_missing = not (MODELS_DIR / "naive_bayes.joblib").exists()


def test_missing_model_files_give_clear_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="python -m src.train"):
        load_models(tmp_path)


@pytest.mark.parametrize("bad", ["", "   ", None, 123, "x" * 6000])
def test_invalid_input_is_rejected(bad):
    with pytest.raises(ValueError):
        validate_message(bad)


@pytest.mark.skipif(models_missing, reason="models not trained yet")
def test_all_three_models_load():
    assert len(load_models()) == 3


@pytest.mark.skipif(models_missing, reason="models not trained yet")
def test_obvious_spam_and_ham():
    models = load_models()
    spam = predict_all(models, "Congratulations! You have won a free prize. Claim now.")
    ham = predict_all(models, "Hey, are you coming to college tomorrow?")
    assert all(r["label"] == "Spam" for r in spam.values())
    assert all(r["label"] == "Ham" for r in ham.values())


@pytest.mark.skipif(models_missing, reason="models not trained yet")
def test_special_characters_do_not_crash():
    result = predict_all(load_models(), "@@@ ### 😀😀")
    assert all(r["label"] in {"Spam", "Ham"} for r in result.values())
