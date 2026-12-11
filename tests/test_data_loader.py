"""Tests for dataset loading (both file formats, missing file, duplicates)."""
import pandas as pd
import pytest

from src.data_loader import clean_dataset, find_dataset_file, load_raw_dataset


def test_reads_original_uci_tab_format(tmp_path):
    f = tmp_path / "SMSSpamCollection"
    f.write_text('ham\tHello "friend", how are you?\nspam\tWIN cash now\tnow\nbadline\n', encoding="utf-8")
    df, info = load_raw_dataset(f)
    assert list(df.columns) == ["label", "message"]
    assert len(df) == 2
    assert df.loc[1, "message"] == "WIN cash now\tnow"   # only the first tab separates label/message
    assert info["unreadable_lines"] == 1


def test_reads_csv_copy(tmp_path):
    f = tmp_path / "spam.csv"
    pd.DataFrame({"v1": ["ham", "spam"], "v2": ["hi", "free prize"], "Unnamed: 2": [None, None]}).to_csv(
        f, index=False, encoding="latin-1")
    df, _ = load_raw_dataset(f)
    assert df["label"].tolist() == ["ham", "spam"]


def test_missing_dataset_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="SMSSpamCollection"):
        find_dataset_file(tmp_path)


def test_duplicates_and_empty_messages_removed():
    df = pd.DataFrame({"label": ["ham", "ham", "spam", "ham"], "message": ["hi", "hi", "win", "  "]})
    clean, stats = clean_dataset(df)
    assert len(clean) == 2
    assert stats["duplicate_rows_removed"] == 1
    assert stats["empty_messages"] == 1


def test_real_dataset_loads_if_present():
    try:
        path = find_dataset_file()
    except FileNotFoundError:
        pytest.skip("dataset not downloaded yet")
    df, _ = load_raw_dataset(path)
    assert len(df) > 5000
    assert set(df["label"]) == {"ham", "spam"}
