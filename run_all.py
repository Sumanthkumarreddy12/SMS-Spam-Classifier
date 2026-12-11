"""
run_all.py - runs the whole pipeline in the correct order.

    python run_all.py

1. EDA (charts + statistics)   2. training   3. evaluation + comparison
4. manual test cases           Then start the app with:  streamlit run app.py
"""
import time

from src.eda import run_eda
from src.evaluation import evaluate_all
from src.test_cases import run_test_cases
from src.train import train_all

if __name__ == "__main__":
    start = time.perf_counter()
    print("=" * 70, "\nSTEP 1/4  Exploratory data analysis")
    summary = run_eda()
    print(f"  {summary['rows_raw']} messages read, {summary['duplicate_rows_removed']} duplicates removed, "
          f"{summary['spam_pct']}% spam")
    print("=" * 70, "\nSTEP 2/4  Training the three models")
    train_all()
    print("=" * 70, "\nSTEP 3/4  Evaluation on the test set")
    table, best, robust = evaluate_all()
    print(table[["Model", "Accuracy", "Precision", "Recall", "F1-score", "FP", "FN"]].round(4).to_string(index=False))
    print("  Robustness check over 10 random splits:")
    print(robust.to_string(index=False))
    print(f"  Best model: {best['best_model']}  ({best['reason']})")
    print("=" * 70, "\nSTEP 4/4  Manual test cases")
    cases = run_test_cases()
    print(cases[["Test case", "Category", "Expected", "Status"]].to_string(index=False))
    print("=" * 70)
    print(f"Done in {time.perf_counter() - start:.1f} s. Results are in the reports/ folder.")
    print("Start the app with:  streamlit run app.py")
