"""Tests for Bulk SMS Detection (file reading, validation, batch prediction, CSV report)."""
import io

import pandas as pd
import pytest

from src.bulk import (BulkFileError, load_uploaded_file, predict_dataframe, prepare_messages, summarise,
                      to_csv_bytes, validate_upload)
from src.config import MODELS_DIR
from src.predict import load_models, predict_all

models_missing = not (MODELS_DIR / "naive_bayes.joblib").exists()
needs_models = pytest.mark.skipif(models_missing, reason="models not trained yet")

SPAM = "Congratulations! You have won a free prize. Claim now."
HAM = "Hey, are you coming to college tomorrow?"


def xlsx_bytes(df):
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


def test_txt_one_message_per_line_and_blank_lines_skipped():
    df, col, _ = load_uploaded_file("m.txt", f"{SPAM}\n\n  \n{HAM}\n".encode())
    assert col == "message" and df["message"].tolist() == [SPAM, HAM]


def test_txt_in_uci_format_keeps_actual_label():
    df, _, _ = load_uploaded_file("m.txt", f"spam\t{SPAM}\nham\t{HAM}\n".encode())
    assert df["actual_label"].tolist() == ["Spam", "Ham"]


def test_csv_message_column_detected_case_insensitive():
    data = pd.DataFrame({"ID": [1, 2], "SMS Text": [SPAM, HAM], "Label": ["spam", "ham"]}).to_csv(index=False)
    df, col, label = load_uploaded_file("m.csv", data.encode())
    assert col == "SMS Text" and label == "Label"


def test_csv_semicolon_separator():
    df, col, _ = load_uploaded_file("m.csv", f"id;message\n1;{HAM}\n2;{SPAM}\n".encode())
    assert col == "message" and len(df) == 2


def test_xlsx_upload():
    data = xlsx_bytes(pd.DataFrame({"message": [SPAM, None, HAM]}))
    df, col, _ = load_uploaded_file("m.xlsx", data)
    clean, info = prepare_messages(df, col)
    assert len(clean) == 2 and info["empty_skipped"] == 1


@pytest.mark.parametrize("name,data", [("m.txt", b""), ("m.csv", b""), ("m.txt", b"\n \n\n")])
def test_empty_files_rejected(name, data):
    with pytest.raises(BulkFileError):
        load_uploaded_file(name, data)


@pytest.mark.parametrize("name", ["m.pdf", "m.docx", "m.json", "noextension"])
def test_invalid_file_format_rejected(name):
    with pytest.raises(BulkFileError, match="Unsupported file type"):
        validate_upload(name, b"hello")


def test_file_too_large_rejected():
    with pytest.raises(BulkFileError, match="too large"):
        validate_upload("m.txt", b"a" * (5 * 1024 * 1024 + 1))


def test_broken_excel_file_rejected():
    with pytest.raises(BulkFileError, match="could not be read"):
        load_uploaded_file("m.xlsx", b"this is not an excel file")


def test_missing_message_column_numbers_only():
    data = pd.DataFrame({"id": [1, 2], "phone": [98765, 12345]}).to_csv(index=False)
    with pytest.raises(BulkFileError, match="No column with SMS text"):
        load_uploaded_file("m.csv", data.encode())


def test_ambiguous_columns_need_user_choice():
    data = pd.DataFrame({"sender": ["Ravi Kumar", "Bank Alerts"], "note": [HAM, SPAM]}).to_csv(index=False)
    df, col, _ = load_uploaded_file("m.csv", data.encode())
    assert col is None                          # app then asks the user to pick the column
    clean, _ = prepare_messages(df, "note")
    assert clean["message"].tolist() == [HAM, SPAM]


def test_all_rows_empty_rejected():
    df = pd.DataFrame({"message": [None, "  ", ""]})
    with pytest.raises(BulkFileError, match="No messages"):
        prepare_messages(df, "message")


@needs_models
@pytest.mark.parametrize("model_name", ["Multinomial Naive Bayes", "Logistic Regression", "Linear SVM"])
def test_bulk_prediction_matches_single_prediction_for_every_model(model_name):
    models = load_models()
    messages = [SPAM, HAM, "ok", "@@@ ### !!!", "hlo bro wru? cm 2 mrkt 2day"]
    result = predict_dataframe(models[model_name], pd.DataFrame({"message": messages}))
    single = [predict_all(models, m)[model_name]["label"] for m in messages]
    assert result["Prediction"].tolist() == single
    assert result["S.No"].tolist() == [1, 2, 3, 4, 5]


@needs_models
def test_summary_and_csv_report():
    models = load_models()
    df = pd.DataFrame({"message": [SPAM, HAM], "actual_label": ["Spam", "Ham"]})
    result = predict_dataframe(models["Linear SVM"], df)
    s = summarise(result)
    assert s["total"] == 2 and s["spam"] + s["ham"] == 2 and s["spam_pct"] + s["ham_pct"] == 100
    report = pd.read_csv(io.BytesIO(to_csv_bytes(result)), encoding="utf-8-sig")
    assert list(report.columns[:3]) == ["S.No", "SMS message", "Prediction"]
    assert len(report) == 2
