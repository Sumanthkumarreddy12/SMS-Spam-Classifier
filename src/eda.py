"""
eda.py
------
Exploratory Data Analysis (EDA). Everything here is calculated from the
dataset file you downloaded - nothing is typed in by hand.

Run:   python -m src.eda
Output:
    reports/eda_summary.json          all numbers (counts, %, lengths ...)
    reports/top_words_spam.csv        most common spam words
    reports/top_words_ham.csv         most common ham words
    reports/figures/eda_*.png         the six required charts
"""
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")                      # draw charts to files (no window needed)
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

from src.config import CLASS_COLORS, FIGURES_DIR, REPORTS_DIR
from src.data_loader import clean_dataset, load_raw_dataset
from src.preprocessing import clean_text, tokenize

PLACEHOLDERS = {"numtoken": "a number", "phonetoken": "a phone number (5+ digits)",
                "currencytoken": "a money symbol", "urltoken": "a web link", "emailtoken": "an e-mail address"}

sns.set_theme(style="whitegrid", rc={"grid.color": "#e6e6e6", "axes.edgecolor": "#bbbbbb"})
TEXT = "#191919"
MUTED = "#666666"


def _finish(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(fig)


def basic_statistics(raw, clean, info):
    """Dictionary of the key numbers used in the report and the app."""
    counts = clean["label"].value_counts()
    lengths = clean.assign(chars=clean["message"].str.len(),
                           words=clean["message"].str.split().str.len())
    by_class = lengths.groupby("label")[["chars", "words"]].agg(["mean", "median", "min", "max"]).round(1)

    raw_counts = raw["label"].value_counts()
    return {
        **info,
        "columns": list(raw.columns),
        "raw_ham": int(raw_counts.get("ham", 0)),
        "raw_spam": int(raw_counts.get("spam", 0)),
        "raw_spam_pct": round(100 * raw_counts.get("spam", 0) / len(raw), 2),
        "ham": int(counts.get("ham", 0)),
        "spam": int(counts.get("spam", 0)),
        "ham_pct": round(100 * counts.get("ham", 0) / len(clean), 2),
        "spam_pct": round(100 * counts.get("spam", 0) / len(clean), 2),
        "length_chars": {lbl: by_class.loc[lbl, "chars"].to_dict() for lbl in by_class.index},
        "length_words": {lbl: by_class.loc[lbl, "words"].to_dict() for lbl in by_class.index},
    }


def word_frequencies(clean, label, top_n=20):
    """Count words in all messages of one class. Uses a Counter (a dictionary word -> count)."""
    counter = Counter()
    for message in clean.loc[clean["label"] == label, "message"]:
        counter.update(w for w in tokenize(message) if w not in PLACEHOLDERS)
    return counter, pd.DataFrame(counter.most_common(top_n), columns=["word", "count"])


def clue_presence(clean):
    """Percentage of messages in each class that contain a number, phone number, link ..."""
    cleaned = clean.assign(c=clean["message"].map(clean_text))
    rows = []
    for token, meaning in PLACEHOLDERS.items():
        has = cleaned["c"].str.split().map(lambda words, t=token: t in words)
        rows.append({"clue": f"Contains {meaning}",
                     "ham_pct": round(100 * has[cleaned["label"] == "ham"].mean(), 1),
                     "spam_pct": round(100 * has[cleaned["label"] == "spam"].mean(), 1)})
    return pd.DataFrame(rows)


def plot_clue_presence(clues):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = range(len(clues))
    ax.barh([i + 0.2 for i in y], clues["ham_pct"], height=0.38, color=CLASS_COLORS["ham"], label="Ham")
    ax.barh([i - 0.2 for i in y], clues["spam_pct"], height=0.38, color=CLASS_COLORS["spam"], label="Spam")
    for i, row in clues.iterrows():
        ax.text(row["spam_pct"] + 1, i - 0.2, f"{row['spam_pct']:.1f}%", va="center", fontsize=8, color=TEXT)
        ax.text(row["ham_pct"] + 1, i + 0.2, f"{row['ham_pct']:.1f}%", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(list(y), clues["clue"])
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("% of messages in the class")
    ax.set_title("Spam clues: numbers, phone numbers, money and links", color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc="lower right")
    _finish(fig, "eda_08_spam_clues.png")


def plot_class_counts(clean):
    counts = clean["label"].value_counts().reindex(["ham", "spam"])
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars = ax.bar(counts.index.str.title(), counts.values, width=0.5,
                  color=[CLASS_COLORS["ham"], CLASS_COLORS["spam"]])
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], padding=3, color=TEXT)
    ax.set_title("Number of messages per class (after removing duplicates)", color=TEXT, fontsize=11)
    ax.set_ylabel("Messages")
    ax.set_ylim(0, counts.max() * 1.12)
    _finish(fig, "eda_01_class_counts.png")


def plot_class_percentage(clean):
    pct = clean["label"].value_counts(normalize=True).reindex(["ham", "spam"]) * 100
    fig, ax = plt.subplots(figsize=(7, 2.2))
    left = 0
    for label in ["ham", "spam"]:
        ax.barh([0], [pct[label]], left=left, color=CLASS_COLORS[label], height=0.5,
                edgecolor="white", linewidth=2)
        if pct[label] > 25:
            ax.text(left + pct[label] / 2, 0, f"{label.title()}  {pct[label]:.1f}%",
                    ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        else:   # small segment: write the label above the bar so it fits
            ax.text(left + pct[label] / 2, 0.36, f"{label.title()}  {pct[label]:.1f}%",
                    ha="center", va="bottom", color=TEXT, fontsize=11, fontweight="bold")
        left += pct[label]
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.4, 0.75)
    ax.set_yticks([])
    ax.set_xlabel("Share of all messages (%)")
    ax.set_title("Spam vs ham percentage - the dataset is imbalanced", color=TEXT, fontsize=11)
    ax.grid(False)
    _finish(fig, "eda_02_class_percentage.png")


def plot_length_distribution(clean):
    data = clean.assign(length=clean["message"].str.len())
    data = data[data["length"] <= 300]        # a few very long ham messages would squash the chart
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label in ["ham", "spam"]:
        subset = data.loc[data["label"] == label, "length"]
        ax.hist(subset, bins=50, alpha=0.6, color=CLASS_COLORS[label],
                label=f"{label.title()} (median {subset.median():.0f} chars)", density=True)
    ax.set_title("Message length distribution by class", color=TEXT, fontsize=11)
    ax.set_xlabel("Message length (characters)")
    ax.set_ylabel("Density (share of messages)")
    ax.legend(frameon=False)
    ax.text(1.0, -0.2, "Messages longer than 300 characters not shown", transform=ax.transAxes,
            ha="right", fontsize=8, color=MUTED)
    _finish(fig, "eda_03_length_distribution.png")


def plot_length_boxplot(clean):
    data = clean.assign(length=clean["message"].str.len(), Class=clean["label"].str.title())
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    sns.boxplot(data=data, x="length", y="Class", hue="Class", ax=ax, showfliers=False, legend=False,
                palette={"Ham": CLASS_COLORS["ham"], "Spam": CLASS_COLORS["spam"]}, width=0.5)
    ax.set_title("Average message length by class (box = middle 50%)", color=TEXT, fontsize=11)
    ax.set_xlabel("Message length (characters)")
    ax.set_ylabel("")
    _finish(fig, "eda_04_length_boxplot.png")


def plot_top_words(spam_top, ham_top):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, table, label in [(axes[0], spam_top, "spam"), (axes[1], ham_top, "ham")]:
        t = table.iloc[::-1]
        ax.barh(t["word"], t["count"], color=CLASS_COLORS[label], height=0.65)
        ax.set_title(f"Top 20 words in {label.upper()} messages", color=TEXT, fontsize=11)
        ax.set_xlabel("Number of occurrences")
        ax.tick_params(axis="y", labelsize=9)
    fig.text(0.5, 0.005, "After cleaning and stop-word removal. Placeholders for numbers, phone numbers, "
             "money symbols and links are shown separately (eda_08_spam_clues.png).",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "eda_05_top_words.png", dpi=150)
    plt.close(fig)


def plot_wordcloud(counter, label):
    colormap = "Oranges" if label == "spam" else "Blues"
    cmap = plt.get_cmap(colormap)

    def dark_colours(*args, **kwargs):          # only use the darker half of the colour scale
        rnd = kwargs.get("random_state")
        r, g, b, _ = cmap(0.55 + 0.45 * rnd.random())
        return f"rgb({int(r * 255)}, {int(g * 255)}, {int(b * 255)})"

    cloud = WordCloud(width=900, height=450, background_color="white", color_func=dark_colours,
                      max_words=120, random_state=42).generate_from_frequencies(counter)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"Word cloud - {label.upper()} messages (bigger word = more frequent)", color=TEXT, fontsize=11)
    _finish(fig, f"eda_0{6 if label == 'spam' else 7}_wordcloud_{label}.png")


def run_eda():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    raw, info = load_raw_dataset()
    clean, cleaning_stats = clean_dataset(raw)
    info.update(cleaning_stats)

    summary = basic_statistics(raw, clean, info)
    spam_counter, spam_top = word_frequencies(clean, "spam")
    ham_counter, ham_top = word_frequencies(clean, "ham")
    summary["top_spam_words"] = spam_top.head(10)["word"].tolist()
    summary["top_ham_words"] = ham_top.head(10)["word"].tolist()

    clues = clue_presence(clean)
    summary["spam_clues"] = clues.to_dict(orient="records")
    clues.to_csv(REPORTS_DIR / "spam_clues.csv", index=False)

    plot_clue_presence(clues)
    plot_class_counts(clean)
    plot_class_percentage(clean)
    plot_length_distribution(clean)
    plot_length_boxplot(clean)
    plot_top_words(spam_top, ham_top)
    plot_wordcloud(spam_counter, "spam")
    plot_wordcloud(ham_counter, "ham")

    spam_top.to_csv(REPORTS_DIR / "top_words_spam.csv", index=False)
    ham_top.to_csv(REPORTS_DIR / "top_words_ham.csv", index=False)
    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps(result, indent=2))
    print(f"\nCharts saved in {FIGURES_DIR}")
