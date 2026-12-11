"""
evaluation.py
-------------
Tests the three saved models on the SAME held-out test messages and
produces the comparison table and charts.

Run:   python -m src.evaluation      (after python -m src.train)

Positive class = SPAM (label 1). So:
  TP = spam correctly caught         FN = spam that slipped through
  FP = real (ham) message wrongly flagged as spam   TN = ham correctly allowed
"""
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.config import FIGURES_DIR, MODEL_COLORS, MODEL_FILES, MODELS_DIR, REPORTS_DIR

TEXT = "#191919"
MUTED = "#666666"
METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]


def time_prediction(model, X, repeats=5):
    """Median time (seconds) to predict the whole test set, over several repeats."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(X)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def choose_best_model(table, robust=None):
    """
    Rule:
      1. highest F1-score on the test set, because F1 balances precision (don't block
         real messages) and recall (catch spam) on an imbalanced dataset;
      2. if F1 is equal to 3 decimals -> higher precision wins;
      3. if still equal (identical results on the test set) -> higher mean F1 over the
         10 random splits of the robustness check wins (more stable evidence).
    Returns (best model name, explanation text).
    """
    t = table.copy()
    t["_f1"] = t["F1-score"].round(3)
    t["_p"] = t["Precision"].round(3)
    t["_robust"] = t["Model"].map(robust.set_index("Model")["F1-score mean"]) if robust is not None else 0
    ranked = t.sort_values(["_f1", "_p", "_robust"], ascending=False).reset_index(drop=True)
    best, second = ranked.iloc[0], ranked.iloc[1]
    if best["_f1"] != second["_f1"]:
        reason = f"highest test F1-score ({best['F1-score']:.4f})"
    elif best["_p"] != second["_p"]:
        reason = f"F1 tied with {second['Model']}; higher precision ({best['Precision']:.4f})"
    else:
        reason = (f"identical test results to {second['Model']} (F1 {best['F1-score']:.4f}, precision "
                  f"{best['Precision']:.4f}); tie broken by higher mean F1 over 10 random splits "
                  f"({best['_robust']:.4f} vs {second['_robust']:.4f})")
    return best["Model"], reason


def plot_metric(table, metric):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(table["Model"], table[metric], width=0.5,
                  color=[MODEL_COLORS[m] for m in table["Model"]])
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in table[metric]], padding=3, color=TEXT, fontsize=10)
    low = max(0.0, table[metric].min() - 0.10)
    ax.set_ylim(low, 1.0)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} on the test set (spam = positive class)", color=TEXT, fontsize=11)
    ax.text(0.0, -0.16, f"Y-axis starts at {low:.0%} to make differences visible",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"cmp_{metric.lower().replace('-', '')}.png", dpi=150)
    plt.close(fig)


def plot_all_metrics(table):
    fig, ax = plt.subplots(figsize=(9, 4.3))
    x = np.arange(len(METRICS))
    width = 0.26
    for i, (_, row) in enumerate(table.iterrows()):
        values = [row[m] for m in METRICS]
        bars = ax.bar(x + (i - 1) * width, values, width - 0.02, label=row["Model"],
                      color=MODEL_COLORS[row["Model"]])
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], fontsize=7, padding=2, color=TEXT)
    low = max(0.0, table[METRICS].min().min() - 0.08)
    ax.set_ylim(low, 1.02)
    ax.set_xticks(x, METRICS)
    ax.set_title("All metrics side by side (test set)", color=TEXT, fontsize=11)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cmp_all_metrics.png", dpi=150)
    plt.close(fig)


def plot_times(table):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in [(axes[0], "Training time (s)", "Training time (lower is faster)"),
                           (axes[1], "Prediction time per 1,000 msgs (ms)",
                            "Prediction time per 1,000 messages (ms)")]:
        bars = ax.barh(table["Model"], table[col], color=[MODEL_COLORS[m] for m in table["Model"]], height=0.5)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in table[col]], padding=3, color=TEXT, fontsize=9)
        ax.set_title(title, color=TEXT, fontsize=11)
        ax.set_xlim(0, table[col].max() * 1.3)
        ax.invert_yaxis()
    fig.text(0.5, 0.01, "Times measured on one computer; they change from machine to machine. "
             "Prediction time includes text cleaning + TF-IDF.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "cmp_time.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(matrices):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (name, cm) in zip(axes, matrices.items()):
        ax.imshow(cm, cmap="Blues")
        for (i, j), value in np.ndenumerate(cm):
            colour = "white" if value > cm.max() / 2 else TEXT
            ax.text(j, i, f"{value}", ha="center", va="center", fontsize=14, color=colour, fontweight="bold")
        ax.set_xticks([0, 1], ["Ham", "Spam"])
        ax.set_yticks([0, 1], ["Ham", "Spam"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_title(name, color=TEXT, fontsize=11)
        ax.grid(False)
    fig.text(0.5, 0.01, "Top-right = real messages wrongly flagged as spam (false positives).  "
             "Bottom-left = spam that was missed (false negatives).", ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "cmp_confusion_matrices.png", dpi=150)
    plt.close(fig)


def robustness_check(seeds=range(10)):
    """
    One test split can be lucky or unlucky. Here we repeat the whole
    train -> test process on 10 different random stratified splits (same model
    settings as chosen in train.py) and report the mean and standard deviation.
    If the gap between two models is smaller than the standard deviation,
    we should NOT claim one is clearly better.
    """
    from sklearn.base import clone
    from sklearn.model_selection import train_test_split

    from src.config import TEST_SIZE
    from src.data_loader import load_dataset

    df, _ = load_dataset()
    X, y = df["message"], (df["label"] == "spam").astype(int)
    models = {name: joblib.load(MODELS_DIR / f) for name, f in MODEL_FILES.items()}
    rows = []
    for seed in seeds:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
        for name, model in models.items():
            pred = clone(model).fit(X_tr, y_tr).predict(X_te)
            rows.append({"Model": name, "Seed": seed,
                         "Accuracy": accuracy_score(y_te, pred),
                         "Precision": precision_score(y_te, pred, zero_division=0),
                         "Recall": recall_score(y_te, pred, zero_division=0),
                         "F1-score": f1_score(y_te, pred, zero_division=0)})
    runs = pd.DataFrame(rows)
    summary = runs.groupby("Model", sort=False)[METRICS].agg(["mean", "std"]).round(4)
    summary.columns = [f"{m} {s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(REPORTS_DIR / "robustness_10_splits.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(METRICS))
    for i, row in summary.iterrows():
        means = [row[f"{m} mean"] for m in METRICS]
        stds = [row[f"{m} std"] for m in METRICS]
        ax.errorbar(x + (i - 1) * 0.18, means, yerr=stds, fmt="o", markersize=8, capsize=4,
                    color=MODEL_COLORS[row["Model"]], label=row["Model"])
    ax.set_xticks(x, METRICS)
    ax.set_title("Mean ± standard deviation over 10 different random splits", color=TEXT, fontsize=11)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cmp_robustness.png", dpi=150)
    plt.close(fig)
    return summary


def evaluate_all():
    split_path = MODELS_DIR / "test_split.joblib"
    if not split_path.exists():
        raise FileNotFoundError("Models not trained yet. Run:  python -m src.train")
    split = joblib.load(split_path)
    X_test, y_test = split["X_test"], split["y_test"]
    with open(REPORTS_DIR / "training_log.json", encoding="utf-8") as f:
        training_log = json.load(f)["models"]

    rows, matrices, errors = [], {}, []
    for name, filename in MODEL_FILES.items():
        model = joblib.load(MODELS_DIR / filename)
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        predict_seconds = time_prediction(model, X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
            "Training time (s)": training_log[name]["train_time_s"],
            "Prediction time per 1,000 msgs (ms)": 1000 * predict_seconds / len(X_test) * 1000,
            "CV F1 (train, mean)": training_log[name]["cv_f1_mean"],
            "CV F1 (train, std)": training_log[name]["cv_f1_std"],
            "Chosen setting": ", ".join(f"{k}={v}" for k, v in training_log[name]["best_params"].items()),
        })
        matrices[name] = cm
        # keep the wrongly classified test messages for the error analysis
        for message, actual, predicted in zip(X_test, y_test, y_pred):
            if actual != predicted:
                errors.append({"Model": name, "Actual": "spam" if actual else "ham",
                               "Predicted": "spam" if predicted else "ham", "Message": message})

    table = pd.DataFrame(rows)
    robust = robustness_check()
    best, reason = choose_best_model(table, robust)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for metric in METRICS:
        plot_metric(table, metric)
    plot_all_metrics(table)
    plot_times(table)
    plot_confusion_matrices(matrices)

    table.round(4).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(errors).to_csv(REPORTS_DIR / "misclassified_messages.csv", index=False)

    # list every model that reaches the best value (ties are shown as "A = B")
    winners = {m: " = ".join(table.loc[table[m].round(4) == table[m].round(4).max(), "Model"]) for m in METRICS}
    winners["Fastest training"] = table.loc[table["Training time (s)"].idxmin(), "Model"]
    winners["Fastest prediction"] = table.loc[table["Prediction time per 1,000 msgs (ms)"].idxmin(), "Model"]
    summary = {
        "best_model": best,
        "selection_rule": ("Highest F1-score on the test set; if tied, higher precision; if still tied, "
                           "higher mean F1 over 10 random splits."),
        "reason": reason,
        "test_messages": int(len(X_test)),
        "test_spam": int(y_test.sum()),
        "train_messages": int(split["n_train"]),
        "winners_per_metric": winners,
    }
    with open(REPORTS_DIR / "best_model.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return table, summary, robust


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    result_table, result_summary, result_robust = evaluate_all()
    print(result_table.round(4).to_string(index=False))
    print("\n" + json.dumps(result_summary, indent=2))
    print("\nRobustness check (10 random splits, mean and std):")
    print(result_robust.to_string(index=False))
