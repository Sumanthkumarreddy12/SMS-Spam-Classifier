"""Draws docs/architecture.png (system architecture). Run: python docs/make_architecture.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "architecture.png"
BLUE, ORANGE, AQUA, GREY, TEXT = "#dbe9fb", "#fde3d4", "#d3f3ec", "#eeeeee", "#191919"


def box(ax, x, y, w, h, title, sub, colour):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=colour, ec="#888888", lw=1))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=TEXT)
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.5, color="#444444")


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color="#555555", lw=1.2))


fig, ax = plt.subplots(figsize=(14, 7.2))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7.2)
ax.axis("off")

ax.text(0.2, 6.85, "A. TRAINING & EVALUATION (offline, run once)", fontsize=11, fontweight="bold", color=TEXT)
w, h, y = 1.85, 1.1, 5.35
steps = [("UCI dataset", "SMSSpamCollection\nlabel<TAB>message", GREY),
         ("Data loader", "pandas DataFrame\ndrop missing + duplicates", BLUE),
         ("EDA", "spam ratio, lengths,\nCounter word counts", BLUE),
         ("Stratified split", "80% train / 20% test\nrandom_state = 42", BLUE),
         ("Pipeline fit (train only)", "clean_text -> TF-IDF\n-> classifier, 5-fold CV", ORANGE),
         ("Evaluation (test)", "accuracy, precision,\nrecall, F1, CM, time", AQUA)]
xs = [0.2 + i * 2.3 for i in range(len(steps))]
for x, (t, s, c) in zip(xs, steps):
    box(ax, x, y, w, h, t, s, c)
for i in range(len(xs) - 1):
    arrow(ax, xs[i] + w, y + h / 2, xs[i + 1], y + h / 2)

box(ax, 9.4, 3.55, 2.0, 1.0, "models/*.joblib", "3 saved pipelines", GREY)
box(ax, 11.7, 3.55, 2.1, 1.0, "reports/", "CSV, JSON, figures", GREY)
arrow(ax, xs[4] + w / 2, y, 10.4, 4.55)
arrow(ax, xs[5] + w / 2, y, 12.75, 4.55)

ax.text(0.2, 2.95, "B. PREDICTION (Streamlit app, every message)", fontsize=11, fontweight="bold", color=TEXT)
y2 = 1.35
steps2 = [("User input", "SMS typed in app.py", GREY),
          ("Validation", "empty / too long ->\nfriendly warning", BLUE),
          ("Text preprocessing", "lowercase, URL/phone/\nmoney -> placeholders", ORANGE),
          ("TF-IDF transform", "vocabulary lookup (dict)\n-> sparse vector", ORANGE),
          ("Trained model(s)", "Naive Bayes / LogReg /\nLinear SVM", AQUA),
          ("Prediction output", "Spam or Ham + score,\nall-model comparison", AQUA)]
for x, (t, s, c) in zip(xs, steps2):
    box(ax, x, y2, w, h, t, s, c)
for i in range(len(xs) - 1):
    arrow(ax, xs[i] + w, y2 + h / 2, xs[i + 1], y2 + h / 2)
arrow(ax, 10.4, 3.55, xs[4] + w / 2, y2 + h)
arrow(ax, 12.75, 3.55, 12.75, 2.95)
ax.text(12.85, 3.15, "charts & tables\nshown in app", fontsize=7.5, color="#444444", va="center")

ax.text(0.2, 0.55, "Colour key:  grey = files / user   blue = data handling   orange = feature extraction (TF-IDF)   "
        "aqua = machine learning & results", fontsize=8, color="#555555")
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("saved", OUT)
