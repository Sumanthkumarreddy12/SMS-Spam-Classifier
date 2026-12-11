"""
test_cases.py
-------------
Runs the manual test cases required by the project (normal, promotional,
prize, banking, link, short, long, empty, special characters, unusual text)
through ALL three models and writes the testing table.

IMPORTANT: the "Expected" column was written BEFORE running the models,
based on what a human would say. The "Actual" columns come from the models.
A failed case is reported honestly - it is a finding, not something to hide.

Run:   python -m src.test_cases
Output: reports/test_cases.csv
"""
import pandas as pd

from src.config import REPORTS_DIR
from src.predict import has_known_words, load_models, predict_all

LONG_MESSAGE = (
    "Hi Amma, I reached the hostel safely. The train was late by two hours because of the fog, "
    "so I could not call you in the morning. Classes start at nine tomorrow and I still have to "
    "finish the lab record for the data structures practical. I will call you on Sunday evening "
    "after dinner. Please tell Appa not to worry, and keep the pickle ready for next time I come home."
)

# (id, category, message, expected)   expected: "Ham", "Spam" or "Handled" (= no crash, clear message)
TEST_CASES = [
    ("TC01", "Normal personal message", "Hey, are you coming to college tomorrow?", "Ham"),
    ("TC02", "Promotional message",
     "Get 50% OFF on all shoes this weekend only! Visit our store today. Reply STOP to opt out.", "Spam"),
    ("TC03", "Prize-winning message", "Congratulations! You have won a free prize. Claim now.", "Spam"),
    ("TC04", "Banking message (fraud)",
     "URGENT: Your bank account has been suspended. Call 08001234567 now to verify your details.", "Spam"),
    ("TC05", "Banking message (genuine alert)",
     "Your account XX1234 has been credited with Rs 25000 on 05-Dec. Available balance Rs 31250.", "Ham"),
    ("TC06", "Suspicious link message",
     "Your parcel is on hold. Pay the delivery fee at http://bit.ly/pkg-help to release it today.", "Spam"),
    ("TC07", "Short message", "ok", "Ham"),
    ("TC08", "Long message", LONG_MESSAGE, "Ham"),
    ("TC09", "Empty input", "   ", "Handled"),
    ("TC10", "Special characters only", "@@@ ### !!! %%% ***", "Handled"),
    ("TC11", "Unusual text (SMS slang)", "hlo bro wru? cm 2 mrkt 2day 4 shoppin", "Ham"),
    ("TC12", "Unusual text (emojis only)", "😀😀👍🎉", "Handled"),
]


def run_test_cases():
    models = load_models()
    first_model = next(iter(models.values()))
    rows = []
    for case_id, category, message, expected in TEST_CASES:
        row = {"Test case": case_id, "Category": category,
               "Input": message if len(message) <= 90 else message[:87] + "...", "Expected": expected}
        try:
            results = predict_all(models, message)
            known = has_known_words(first_model, message)
            for name, result in results.items():
                row[name] = result["label"]
            labels = [r["label"] for r in results.values()]
            if expected == "Handled":
                # the app shows a warning when no learned word is present
                row["Status"] = "Pass" if not known else "Pass (predicted, see note)"
                row["Note"] = ("No known words: app shows a 'cannot judge reliably' warning"
                               if not known else "Contains known words, so a prediction is shown")
            else:
                matches = sum(label == expected for label in labels)
                row["Status"] = "Pass" if matches == 3 else ("Fail" if matches == 0 else f"Partial ({matches}/3)")
                row["Note"] = "" if known else "No known words in the message"
        except ValueError as error:          # empty / invalid input
            for name in models:
                row[name] = "-"
            row["Status"] = "Pass" if expected == "Handled" else "Fail"
            row["Note"] = f"Input rejected with message: {error}"
        rows.append(row)

    table = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "test_cases.csv", index=False, encoding="utf-8-sig")
    return table


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(run_test_cases().drop(columns=["Input"]).to_string(index=False))
