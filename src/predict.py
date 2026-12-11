"""
predict.py
----------
Loads the saved models and classifies new messages.
Used by the Streamlit app and by the tests.

Example (from the project folder):
    python -m src.predict "Congratulations! You have won a free prize. Claim now."
"""
import sys

import joblib

from src.config import MODEL_FILES, MODELS_DIR
from src.preprocessing import clean_text

MAX_MESSAGE_CHARS = 5000


class ModelNotFoundError(FileNotFoundError):
    """Raised when a model file is missing (models not trained yet)."""


def load_models(models_dir=MODELS_DIR):
    """Return a dictionary {model name: trained pipeline}."""
    models = {}
    for name, filename in MODEL_FILES.items():
        path = models_dir / filename
        if not path.exists():
            raise ModelNotFoundError(
                f"Model file '{filename}' not found in '{models_dir}'. "
                "Train the models first:  python -m src.train")
        models[name] = joblib.load(path)
    return models


def validate_message(message):
    """Check the user input. Returns the stripped message or raises ValueError."""
    if message is None or not isinstance(message, str):
        raise ValueError("Please enter a text message.")
    message = message.strip()
    if not message:
        raise ValueError("The message is empty. Please type an SMS to check.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise ValueError(f"The message is too long (max {MAX_MESSAGE_CHARS} characters).")
    return message


def predict_one(model, message):
    """
    Predict with one model. Returns a dictionary with:
      label : "Spam" or "Ham"
      score : spam probability (Naive Bayes, Logistic Regression)
              or SVM decision value (distance from the hyperplane, >0 means spam)
    """
    label = "Spam" if model.predict([message])[0] == 1 else "Ham"
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        score = float(model.predict_proba([message])[0][1])
        score_type = "Spam probability"
    else:
        score = float(model.decision_function([message])[0])
        score_type = "SVM decision value"
    return {"label": label, "score": score, "score_type": score_type}


def score_info(model):
    """What kind of score a model gives: a probability estimate (NB, LR) or an SVM decision value."""
    if hasattr(model.named_steps["clf"], "predict_proba"):
        return "Spam probability"
    return "SVM decision value"


def predict_batch(model, messages):
    """
    Predict many messages at once with ONE saved pipeline (same cleaning + TF-IDF +
    classifier as single predictions). Returns (labels list, scores list, score type).
    """
    messages = list(messages)
    if not messages:
        return [], [], score_info(model)
    labels = ["Spam" if p == 1 else "Ham" for p in model.predict(messages)]
    if hasattr(model.named_steps["clf"], "predict_proba"):
        scores = model.predict_proba(messages)[:, 1].tolist()
    else:
        scores = model.decision_function(messages).tolist()
    return labels, scores, score_info(model)


def predict_all(models, message):
    """Run every model on the same message. Returns {model name: result}."""
    message = validate_message(message)
    return {name: predict_one(model, message) for name, model in models.items()}


def predict_batch(model, messages):
    """
    Predict many messages at once with ONE saved pipeline (same cleaning + TF-IDF +
    classifier as predict_one, just vectorised - no separate model).
    Returns (labels list, scores list, score_type string).
    """
    messages = [str(m) for m in messages]
    labels = ["Spam" if p == 1 else "Ham" for p in model.predict(messages)]
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        scores = model.predict_proba(messages)[:, 1].tolist()
        score_type = "Spam probability"
    else:
        scores = model.decision_function(messages).tolist()
        score_type = "SVM decision value"
    return labels, scores, score_type


def has_known_words(model, message):
    """True if at least one word of the message exists in the learned vocabulary."""
    vectorizer = model.named_steps["tfidf"]
    return vectorizer.transform([message]).nnz > 0


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "Congratulations! You have won a free prize. Claim now."
    all_models = load_models()
    print("Message :", text)
    print("Cleaned :", clean_text(text))
    for model_name, result in predict_all(all_models, text).items():
        print(f"  {model_name:<25} -> {result['label']:<5} ({result['score_type']}: {result['score']:.3f})")
