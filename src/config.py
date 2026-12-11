"""
config.py
---------
One place for every path and setting used by the project.

Why: if a folder name changes, we change it here only, and every other
file (training, evaluation, the Streamlit app) keeps working.
"""
from pathlib import Path

# Project root = the folder that contains app.py (one level above src/)
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Dataset file names we know how to read (checked in this order).
#   SMSSpamCollection  -> original UCI file (tab separated: label<TAB>message)
#   spam.csv           -> a common CSV re-upload (columns v1, v2) - fallback only
DATASET_CANDIDATES = ["SMSSpamCollection", "SMSSpamCollection.txt", "spam.csv"]

# Reproducibility: the same number gives the same train/test split every run.
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 20% of messages are kept aside for testing
CV_FOLDS = 5              # folds for cross-validation on the training set

# File names of the three saved models
MODEL_FILES = {
    "Multinomial Naive Bayes": "naive_bayes.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Linear SVM": "linear_svm.joblib",
}

# Colours used in every chart (blue / orange / aqua - colour-blind friendly order)
CLASS_COLORS = {"ham": "#257de0", "spam": "#f47230"}
MODEL_COLORS = {
    "Multinomial Naive Bayes": "#257de0",
    "Logistic Regression": "#f47230",
    "Linear SVM": "#00b894",
}
