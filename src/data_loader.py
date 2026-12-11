"""
data_loader.py
--------------
Loads the SMS Spam Collection dataset and cleans it at the *record* level
(missing values, empty messages, duplicates).

The original UCI file `SMSSpamCollection` has NO header. Every line is:
    label<TAB>message
e.g.
    ham<TAB>Go until jurong point, crazy..

We read it line by line (instead of pd.read_csv) because some messages
contain quote characters that confuse the CSV parser.
"""
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, DATASET_CANDIDATES

VALID_LABELS = {"ham", "spam"}


def find_dataset_file(data_dir=DATA_DIR):
    """Return the path of the first dataset file found in data/."""
    data_dir = Path(data_dir)
    for name in DATASET_CANDIDATES:
        path = data_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No dataset found in '{data_dir}'. Download the UCI SMS Spam Collection "
        "zip, extract it and copy the file 'SMSSpamCollection' into the data/ folder. "
        "See data/README.md."
    )


def _read_uci_text_file(path):
    """Read the original tab-separated UCI file. Returns (DataFrame, bad_line_count)."""
    rows, bad_lines = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("\t", 1)          # split only on the FIRST tab
            if len(parts) != 2 or parts[0].strip().lower() not in VALID_LABELS:
                bad_lines += 1
                continue
            rows.append((parts[0].strip().lower(), parts[1]))
    return pd.DataFrame(rows, columns=["label", "message"]), bad_lines


def _read_csv_copy(path):
    """Read the CSV re-upload (columns v1=label, v2=message, latin-1 encoded)."""
    df = pd.read_csv(path, encoding="latin-1")
    df = df.iloc[:, :2]
    df.columns = ["label", "message"]
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    bad = ~df["label"].isin(VALID_LABELS)
    return df[~bad].reset_index(drop=True), int(bad.sum())


def load_raw_dataset(path=None):
    """
    Load the dataset exactly as it is in the file (no rows removed except
    unreadable lines). Returns (DataFrame with columns label, message; info dict).
    """
    path = Path(path) if path else find_dataset_file()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix.lower() == ".csv":
        df, bad = _read_csv_copy(path)
        source_format = "CSV copy (v1, v2 columns)"
    else:
        df, bad = _read_uci_text_file(path)
        source_format = "Original UCI tab-separated text file"

    if df.empty:
        raise ValueError(f"The dataset file '{path.name}' was read but contains no valid rows.")

    info = {"file": path.name, "format": source_format, "unreadable_lines": bad}
    return df, info


def clean_dataset(df):
    """
    Record-level cleaning:
      1. count & drop missing messages
      2. count & drop empty / whitespace-only messages
      3. count & drop exact duplicate messages (keep the first copy)

    Why remove duplicates? The same SMS appearing in both the training set
    and the test set would let the model "remember" the answer, giving an
    over-optimistic score. This is a form of data leakage.
    """
    stats = {"rows_raw": int(len(df))}
    stats["missing_messages"] = int(df["message"].isna().sum())
    df = df.dropna(subset=["message"]).copy()

    df["message"] = df["message"].astype(str)
    empty_mask = df["message"].str.strip() == ""
    stats["empty_messages"] = int(empty_mask.sum())
    df = df[~empty_mask]

    dup_mask = df.duplicated(subset=["message"], keep="first")
    stats["duplicate_rows_removed"] = int(dup_mask.sum())
    stats["duplicate_spam_removed"] = int((dup_mask & (df["label"] == "spam")).sum())
    stats["duplicate_ham_removed"] = int((dup_mask & (df["label"] == "ham")).sum())
    df = df[~dup_mask].reset_index(drop=True)

    stats["rows_clean"] = int(len(df))
    return df, stats


def load_dataset(path=None):
    """Convenience: load + clean. Returns (clean DataFrame, combined info dict)."""
    raw, info = load_raw_dataset(path)
    clean, stats = clean_dataset(raw)
    info.update(stats)
    return clean, info


if __name__ == "__main__":
    data, information = load_dataset()
    print("Dataset loaded")
    for key, value in information.items():
        print(f"  {key:<24}: {value}")
    print(data.head())
