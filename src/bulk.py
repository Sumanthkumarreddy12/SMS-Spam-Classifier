"""
bulk.py
-------
Bulk SMS detection: read many messages from an uploaded TXT, CSV or Excel (XLSX)
file and classify them with one of the SAVED models.

Nothing is retrained here. Every message goes through exactly the same pipeline as a
single prediction (clean_text -> fitted TF-IDF -> trained classifier), via
src.predict.predict_batch().

Supported files
  .txt   one message per line (blank lines skipped). Lines in the UCI format
         "ham<TAB>message" are also understood: the label becomes "Actual label".
  .csv   a column with the messages, e.g. "message", "sms", "text" (found automatically)
  .xlsx  same as CSV (first sheet is read)
"""
import io
from pathlib import Path

import pandas as pd

from src.predict import MAX_MESSAGE_CHARS, predict_batch

MAX_FILE_BYTES = 5 * 1024 * 1024       # 5 MB
MAX_MESSAGES = 10_000
ALLOWED_EXTENSIONS = {".txt", ".csv", ".xlsx"}

# Column names we recognise automatically (compared in lower case, spaces removed)
MESSAGE_COLUMN_NAMES = ["message", "messages", "sms", "smstext", "text", "msg", "content", "body", "v2"]
LABEL_COLUMN_NAMES = ["label", "labels", "class", "category", "actual", "v1", "target"]


class BulkFileError(ValueError):
    """A problem with the uploaded file that the user can fix (shown as a warning)."""


def _normalise(name):
    return str(name).strip().lower().replace(" ", "").replace("_", "")


def _decode(data):
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise BulkFileError("The file could not be read as text.")


def validate_upload(filename, data):
    """Check extension, size and emptiness. Returns the lower-case extension."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise BulkFileError(f"Unsupported file type '{ext or 'none'}'. Please upload a .txt, .csv or .xlsx file.")
    if len(data) == 0:
        raise BulkFileError("The uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise BulkFileError(f"The file is too large ({len(data) / 1_048_576:.1f} MB). Maximum is "
                            f"{MAX_FILE_BYTES // 1_048_576} MB.")
    return ext


def read_txt(data):
    """One message per line. Returns a DataFrame with 'message' (and 'actual_label' if present)."""
    rows = []
    for line in _decode(data).splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) == 2 and parts[0].strip().lower() in {"ham", "spam"}:
            rows.append({"message": parts[1].strip(), "actual_label": parts[0].strip().title()})
        else:
            rows.append({"message": line.strip(), "actual_label": None})
    df = pd.DataFrame(rows, columns=["message", "actual_label"])
    if df["actual_label"].isna().all():
        df = df.drop(columns=["actual_label"])
    return df


def read_table(data, ext):
    """Read a CSV or XLSX file into a DataFrame (all columns, as uploaded)."""
    try:
        if ext == ".csv":
            text = _decode(data)
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)   # sep=None: detect , ; or tab
        else:
            df = pd.read_excel(io.BytesIO(data), dtype=str)
    except BulkFileError:
        raise
    except Exception as error:                     # broken / not really CSV or Excel
        raise BulkFileError(f"The file could not be read as {ext.upper()[1:]}: {error}") from error
    if df.dropna(how="all").empty or len(df.columns) == 0:
        raise BulkFileError("The file has no data rows.")
    return df


def detect_message_column(df):
    """Return the name of the column that holds the SMS text, or None if unsure."""
    for wanted in MESSAGE_COLUMN_NAMES:
        for col in df.columns:
            if _normalise(col) == wanted:
                return col
    text_columns = [c for c in df.columns if _looks_like_text(df[c])]
    return text_columns[0] if len(text_columns) == 1 else None


def detect_label_column(df, message_column):
    for col in df.columns:
        if col != message_column and _normalise(col) in LABEL_COLUMN_NAMES:
            values = set(df[col].dropna().astype(str).str.strip().str.lower())
            if values and values <= {"ham", "spam"}:
                return col
    return None


def _looks_like_text(series):
    """True if the column mostly contains words (not numbers or IDs)."""
    values = series.dropna().astype(str).str.strip()
    if values.empty:
        return False
    has_letters = values.str.contains(r"[A-Za-z]{2,}", regex=True)
    return has_letters.mean() >= 0.5


def text_columns(df):
    """Text columns the user can choose from, longest average text first (most likely the messages)."""
    cols = [c for c in df.columns if _looks_like_text(df[c])]
    return sorted(cols, key=lambda c: df[c].dropna().astype(str).str.len().mean(), reverse=True)


def prepare_messages(df, message_column, label_column=None):
    """
    Keep only usable rows. Returns (clean DataFrame with 'message' [+ 'actual_label'], info dict).
    Missing / empty messages are skipped and counted, long messages are cut to the app limit.
    """
    if message_column not in df.columns:
        raise BulkFileError(f"Column '{message_column}' was not found in the file.")
    out = pd.DataFrame({"message": df[message_column]})
    if label_column:
        out["actual_label"] = df[label_column].astype(str).str.strip().str.title()
    elif "actual_label" in df.columns:
        out["actual_label"] = df["actual_label"]

    total_rows = len(out)
    out["message"] = out["message"].astype("string").str.strip()
    empty = out["message"].isna() | (out["message"] == "")
    out = out[~empty].copy()
    truncated = int((out["message"].str.len() > MAX_MESSAGE_CHARS).sum())
    out["message"] = out["message"].str.slice(0, MAX_MESSAGE_CHARS).astype(str)

    if out.empty:
        raise BulkFileError("No messages were found in the file (all rows are empty).")
    if len(out) > MAX_MESSAGES:
        raise BulkFileError(f"The file has {len(out):,} messages. The maximum is {MAX_MESSAGES:,}.")
    info = {"rows_in_file": total_rows, "empty_skipped": int(empty.sum()), "truncated": truncated}
    return out.reset_index(drop=True), info


def load_uploaded_file(filename, data):
    """
    Validate + read an upload. Returns (raw DataFrame, detected message column or None,
    detected label column or None). For TXT files the message column is always 'message'.
    """
    ext = validate_upload(filename, data)
    if ext == ".txt":
        df = read_txt(data)
        if df.empty:
            raise BulkFileError("The text file contains no messages (only blank lines).")
        return df, "message", None
    df = read_table(data, ext)
    message_column = detect_message_column(df)
    label_column = detect_label_column(df, message_column) if message_column else None
    if not text_columns(df):
        raise BulkFileError("No column with SMS text was found. The file needs a column such as "
                            "'message', 'sms' or 'text'.")
    return df, message_column, label_column


def predict_dataframe(model, messages_df):
    """Classify every message with one saved pipeline. Returns the results table."""
    labels, scores, score_type = predict_batch(model, messages_df["message"].tolist())
    result = pd.DataFrame({
        "S.No": range(1, len(messages_df) + 1),
        "SMS message": messages_df["message"].values,
        "Prediction": labels,
        score_type: [round(s, 4) for s in scores],
    })
    if "actual_label" in messages_df.columns and messages_df["actual_label"].notna().any():
        result["Actual label"] = messages_df["actual_label"].values
        result["Correct?"] = ["Yes" if a == p else "No" for a, p in zip(result["Actual label"], labels)]
    return result


def summarise(result):
    """Counts and percentages for the summary cards."""
    total = len(result)
    spam = int((result["Prediction"] == "Spam").sum())
    ham = total - spam
    summary = {"total": total, "spam": spam, "ham": ham,
               "spam_pct": round(100 * spam / total, 2) if total else 0.0,
               "ham_pct": round(100 * ham / total, 2) if total else 0.0}
    if "Correct?" in result.columns:
        summary["agreement_pct"] = round(100 * (result["Correct?"] == "Yes").mean(), 2)
    return summary


def to_csv_bytes(result):
    """CSV report (UTF-8 with BOM so Excel shows symbols like £ correctly)."""
    return result.to_csv(index=False).encode("utf-8-sig")
