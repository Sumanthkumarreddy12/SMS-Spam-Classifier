"""
train.py
--------
Trains the three classifiers on exactly the same data split.

Run:   python -m src.train

Steps
 1. Load + clean the dataset (duplicates removed).
 2. Stratified 80/20 train-test split with a fixed random_state
    (stratified = both parts keep the same spam percentage).
 3. For each model build a Pipeline:  TF-IDF  ->  classifier
    The pipeline guarantees the vectorizer is fitted ONLY on training data.
 4. Choose the main setting of each model (alpha or C) with 5-fold
    cross-validation on the TRAINING set only. The test set is never looked at.
 5. Train the final model, record the training time, save it with joblib.
 6. Save the test split so evaluation.py uses the very same messages.
"""
import json
import time

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import CV_FOLDS, MODEL_FILES, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from src.data_loader import load_dataset
from src.preprocessing import STOP_WORDS, clean_text


def build_vectorizer():
    """
    TF-IDF settings and why:
      preprocessor=clean_text  our own cleaning (keeps URL/number/money clues)
      stop_words=STOP_WORDS     drop very common words, but keep spam words like 'call', 'free'
      ngram_range=(1, 2)        single words AND word pairs ("call now", "you won")
      min_df=2                  ignore words seen in only one training message (typos, IDs)
      sublinear_tf=True         a word repeated 10 times is not 10x more important
    """
    return TfidfVectorizer(
        preprocessor=clean_text,
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


def model_definitions():
    """Each model + the small list of values tried for its main setting."""
    return {
        "Multinomial Naive Bayes": (MultinomialNB(), {"clf__alpha": [0.01, 0.05, 0.1, 0.5, 1.0]}),
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE),
            {"clf__C": [0.1, 1, 10, 100]},
        ),
        "Linear SVM": (LinearSVC(random_state=RANDOM_STATE), {"clf__C": [0.01, 0.1, 1, 10]}),
    }


def split_data(df):
    """Stratified, reproducible split. Labels: spam = 1, ham = 0."""
    X = df["message"]
    y = (df["label"] == "spam").astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def train_all():
    df, info = load_dataset()
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Dataset: {info['file']}  ({info['rows_clean']} unique messages)")
    print(f"Train: {len(X_train)} messages ({y_train.mean():.1%} spam) | "
          f"Test: {len(X_test)} messages ({y_test.mean():.1%} spam)\n")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    training_log = {}

    for name, (classifier, grid) in model_definitions().items():
        pipeline = Pipeline([("tfidf", build_vectorizer()), ("clf", classifier)])

        # 1) choose the setting with cross-validation on TRAINING data only
        search = GridSearchCV(pipeline, grid, scoring="f1", cv=cv, n_jobs=1)
        search.fit(X_train, y_train)
        best_params = search.best_params_
        cv_mean = search.cv_results_["mean_test_score"][search.best_index_]
        cv_std = search.cv_results_["std_test_score"][search.best_index_]

        # 2) train the final model once more with that setting and TIME it
        final_model = Pipeline([("tfidf", build_vectorizer()), ("clf", classifier)])
        final_model.set_params(**best_params)
        start = time.perf_counter()
        final_model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start

        joblib.dump(final_model, MODELS_DIR / MODEL_FILES[name])
        vocab_size = len(final_model.named_steps["tfidf"].vocabulary_)
        training_log[name] = {
            "best_params": {k.replace("clf__", ""): v for k, v in best_params.items()},
            "cv_f1_mean": round(float(cv_mean), 4),
            "cv_f1_std": round(float(cv_std), 4),
            "train_time_s": round(train_seconds, 4),
            "vocabulary_size": vocab_size,
        }
        print(f"{name:<25} best {training_log[name]['best_params']}  "
              f"CV F1 = {cv_mean:.4f} ± {cv_std:.4f}  train time = {train_seconds:.3f}s  "
              f"vocabulary = {vocab_size:,}")

    # Save the exact test messages so evaluation uses the same split
    joblib.dump({"X_test": X_test, "y_test": y_test, "n_train": len(X_train)},
                MODELS_DIR / "test_split.joblib")
    with open(REPORTS_DIR / "training_log.json", "w", encoding="utf-8") as f:
        json.dump({"dataset": info, "models": training_log}, f, indent=2)
    print(f"\nModels saved in {MODELS_DIR}")
    return training_log


if __name__ == "__main__":
    train_all()
