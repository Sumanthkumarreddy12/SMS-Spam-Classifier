"""
app.py - Streamlit web application
==================================
SMS Spam Detection System

Run (from the project folder, with the virtual environment active):
    streamlit run app.py

Pages (sidebar):
  1. Home               2. Spam Detection      3. Bulk SMS Detection
  4. Dataset Analytics  5. Model Performance   6. About Project

The app never retrains anything. It reads:
  models/*.joblib            the three trained pipelines (cleaning + TF-IDF + classifier)
  reports/*.json, *.csv      statistics and evaluation results produced by src/
  data/SMSSpamCollection     the dataset (for the length charts), via src.data_loader
Look-and-feel helpers live in src/ui.py; bulk file handling in src/bulk.py.
"""
import json

import pandas as pd
import streamlit as st

from src import ui
from src.bulk import (MAX_FILE_BYTES, MAX_MESSAGES, BulkFileError, load_uploaded_file, predict_dataframe,
                      prepare_messages, summarise, text_columns, to_csv_bytes)
from src.config import FIGURES_DIR, MODEL_FILES, REPORTS_DIR, ROOT_DIR
from src.data_loader import load_dataset
from src.predict import ModelNotFoundError, has_known_words, load_models, predict_all, predict_one

st.set_page_config(page_title="SMS Spam Detection System", page_icon="📩", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

PAGES = ["🏠 Home", "🔍 Spam Detection", "📂 Bulk SMS Detection", "📊 Dataset Analytics",
         "🏆 Model Performance", "ℹ️ About Project"]
MODEL_NAMES = list(MODEL_FILES)
METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]
SAMPLES_DIR = ROOT_DIR / "samples"
PROB_NOTE = ("Spam probability is the model's own estimate (Naive Bayes, Logistic Regression). "
             "It has not been calibrated, so read it as a score, not as a guaranteed chance.")
SVM_NOTE = ("Linear SVM gives a decision value instead of a probability: above 0 means spam, below 0 means ham, "
            "and the further from 0, the more clearly the message falls on that side.")


# ---------------- data loading (cached) ----------------
@st.cache_data
def read_json(name):
    path = REPORTS_DIR / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def read_csv(name):
    path = REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def dataset_lengths():
    """Length of every unique message (same loading + duplicate removal as training)."""
    df, _ = load_dataset()
    return pd.DataFrame({"Class": df["label"].str.title(), "Length": df["message"].str.len()})


def models_or_stop():
    try:
        return get_models()
    except ModelNotFoundError:
        st.error("The trained models were not found in the models/ folder. Run `python -m src.train` "
                 "in the terminal, then restart the app.")
        st.stop()


def missing_results():
    st.warning("Results are not available yet. In the terminal run `python run_all.py`, then refresh this page.")
    st.stop()


def html(block):
    st.markdown(block, unsafe_allow_html=True)


def go_to(page):
    st.session_state["page"] = page


def figure(name, caption=None):
    path = FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


eda = read_json("eda_summary.json")
best = read_json("best_model.json")
comparison = read_csv("model_comparison.csv")
default_model = best["best_model"] if best else MODEL_NAMES[0]

# ---------------- sidebar ----------------
if "page" not in st.session_state:
    st.session_state["page"] = PAGES[0]
with st.sidebar:
    html('<div class="side-brand">📩 SMS Spam Detection<span>Machine learning model comparison</span></div>')
    st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
    st.write("")
    if best and comparison is not None:
        acc = comparison.set_index("Model").loc[best["best_model"], "Accuracy"]
        html(f'<div class="side-box">Recommended model<br><b style="font-size:1.05rem">{ui.esc(best["best_model"])}</b>'
             f'<br>Test accuracy {acc:.2%}</div>')

page = st.session_state["page"]

# =====================================================================
# 1. HOME
# =====================================================================
if page == PAGES[0]:
    models = models_or_stop()
    demo = [("Congratulations! You have won a free prize. Claim now.", None),
            ("Hey, are you coming to college tomorrow?", None)]
    side = "".join(ui.bubble(m, predict_one(models[default_model], m)["label"], f" · {default_model}") for m, _ in demo)
    html(ui.hero("SMS Spam Detection System",
                 "Type or upload SMS messages and three trained machine learning models tell you which ones are "
                 "spam. Built on the UCI SMS Spam Collection, with every result measured on messages the models "
                 "never saw during training.", side))
    st.write("")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.button("🔍 Check a message", type="primary", on_click=go_to, args=(PAGES[1],), width="stretch")
    c2.button("📂 Upload a file", on_click=go_to, args=(PAGES[2],), width="stretch")

    if eda:
        st.subheader("The dataset at a glance")
        cols = st.columns(4)
        stats = [(f"{eda['rows_raw']:,}", "messages in the UCI file", "t-violet"),
                 (f"{eda['rows_clean']:,}", f"unique messages used ({eda['duplicate_rows_removed']} duplicates removed)", "t-blue"),
                 (f"{eda['spam']:,}", f"spam messages · {eda['spam_pct']}%", "t-orange"),
                 (f"{eda['ham']:,}", f"ham messages · {eda['ham_pct']}%", "t-teal")]
        for col, (v, l, t) in zip(cols, stats):
            col.markdown(ui.stat(v, l, t), unsafe_allow_html=True)

    st.subheader("Spam or ham?")
    a, b = st.columns(2)
    a.markdown(ui.card("🚨 Spam", "Unwanted bulk messages: fake prizes, premium-rate numbers, “click this link” "
                       "offers and phishing that tries to steal bank details.", "t-orange"), unsafe_allow_html=True)
    b.markdown(ui.card("✅ Ham", "Normal, wanted messages from friends, family, college or services – the "
                       "messages you actually want to read.", "t-blue"), unsafe_allow_html=True)

    st.subheader("What this project does")
    objectives = ["Explore the data: spam ratio, message length and common words",
                  "Clean text without losing spam clues (links, phone numbers, money symbols)",
                  "Turn text into numbers with TF-IDF",
                  "Train three models on the same data and compare them fairly",
                  "Check single messages or whole files in this app"]
    cols = st.columns(len(objectives))
    for i, (col, o) in enumerate(zip(cols, objectives)):
        col.markdown(ui.card(f"Step {i + 1}", ui.esc(o), "t-white"), unsafe_allow_html=True)

    if comparison is not None:
        st.subheader("Available models")
        cols = st.columns(3)
        about = {"Multinomial Naive Bayes": "Word probabilities + Bayes’ theorem. The fastest and simplest.",
                 "Logistic Regression": "A weight for every word, turned into a spam probability.",
                 "Linear SVM": "The widest-margin boundary between spam and ham."}
        tints = ["t-blue", "t-orange", "t-teal"]
        for col, (_, r), t in zip(cols, comparison.iterrows(), tints):
            star = " 🏆" if best and r["Model"] == best["best_model"] else ""
            col.markdown(ui.card(r["Model"] + star, f"{about[r['Model']]}<br><br><b>Test accuracy {r['Accuracy']:.2%}"
                                 f" · F1 {r['F1-score']:.3f}</b>", t), unsafe_allow_html=True)

# =====================================================================
# 2. SPAM DETECTION (single message)
# =====================================================================
elif page == PAGES[1]:
    models = models_or_stop()
    st.title("🔍 Spam Detection")
    html('<p class="section-intro">Type or paste one SMS, choose a model and press Predict.</p>')

    examples = {"🎁 Prize offer": "Congratulations! You have won a free prize. Claim now.",
                "🏦 Fake bank alert": "URGENT: Your bank account has been suspended. Call 08001234567 now to verify your details.",
                "👋 Friend": "Hey, are you coming to college tomorrow?",
                "💬 SMS slang": "hlo bro wru? cm 2 mrkt 2day 4 shoppin"}

    def set_text(text):
        st.session_state["sms_text"] = text
        st.session_state.pop("single_result", None)

    st.caption("Try an example")
    cols = st.columns(len(examples))
    for col, (label, text) in zip(cols, examples.items()):
        col.button(label, on_click=set_text, args=(text,), width="stretch")

    left, right = st.columns([2, 1])
    with left:
        message = st.text_area("SMS message", key="sms_text", height=150, max_chars=5000,
                               placeholder="Type or paste an SMS message here…")
    with right:
        chosen = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(default_model),
                              help="The recommended model is selected by default.")
        compare = st.toggle("Compare all three models", value=True)
        b1, b2 = st.columns(2)
        predict_clicked = b1.button("Predict", type="primary", width="stretch")
        b2.button("Clear", on_click=set_text, args=("",), width="stretch")

    if predict_clicked:
        try:
            with st.spinner("Analysing the message…"):
                st.session_state["single_result"] = (message, predict_all(models, message))
        except ValueError as error:
            st.session_state.pop("single_result", None)
            st.warning(f"⚠️ {error}")

    if "single_result" in st.session_state:
        text, results = st.session_state["single_result"]
        result = results[chosen]
        v_col, d_col = st.columns([3, 2])
        with v_col:
            html(ui.verdict(result["label"]))
            html(ui.bubble(text, result["label"], f" · {chosen}"))
        with d_col:
            st.markdown(f"**{result['score_type']}** ({chosen})")
            if result["score_type"] == "Spam probability":
                st.progress(min(max(result["score"], 0.0), 1.0), text=f"{result['score']:.3f}")
                st.caption(PROB_NOTE)
            else:
                st.metric("Decision value", f"{result['score']:+.3f}")
                st.caption(SVM_NOTE)
        if not has_known_words(models[chosen], text):
            st.warning("None of the words in this message were seen during training, so the model cannot judge it "
                       "reliably. The answer above is only its default guess.")
        if compare:
            st.subheader("All three models")
            cols = st.columns(3)
            for col, (name, r), tint in zip(cols, results.items(), ["t-blue", "t-orange", "t-teal"]):
                score = f"{r['score']:.3f}" if r["score_type"] == "Spam probability" else f"{r['score']:+.3f}"
                col.markdown(ui.stat(("🚨 " if r["label"] == "Spam" else "✅ ") + r["label"], f"{name} · {r['score_type']} {score}",
                                     tint), unsafe_allow_html=True)
            if len({r["label"] for r in results.values()}) > 1:
                st.info("The models disagree on this message – it is a borderline case.")

# =====================================================================
# 3. BULK SMS DETECTION (file upload)
# =====================================================================
elif page == PAGES[2]:
    models = models_or_stop()
    st.title("📂 Bulk SMS Detection")
    html(f'<p class="section-intro">Upload a file with many SMS messages. TXT: one message per line. CSV or Excel: '
         f'a column with the messages (for example “message”, “sms” or “text”). Up to '
         f'{MAX_FILE_BYTES // 1_048_576} MB and {MAX_MESSAGES:,} messages. Every message goes through the same '
         f'cleaning, TF-IDF and trained model as the single-message page.</p>')

    with st.expander("Need a test file? Download a sample"):
        for name, mime in [("sample_sms.txt", "text/plain"), ("sample_sms_labelled.csv", "text/csv"),
                           ("sample_sms.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")]:
            path = SAMPLES_DIR / name
            if path.exists():
                st.download_button(f"⬇️ {name}", path.read_bytes(), file_name=name, mime=mime, key="dl_" + name)
        st.caption("sample_sms_labelled.csv holds 25 messages from the held-out test set with their true labels, "
                   "so the app can also show how many predictions agree with the labels.")

    left, right = st.columns([2, 1])
    with left:
        upload = st.file_uploader("Drag and drop a file here, or browse", type=["txt", "csv", "xlsx"],
                                  help="Accepted: .txt, .csv, .xlsx")
    with right:
        bulk_model = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(default_model), key="bulk_model")

    if upload is None:
        st.session_state.pop("bulk", None)
        st.info("📤 Upload a .txt, .csv or .xlsx file to start.")
        st.stop()

    data = upload.getvalue()
    try:
        raw, message_col, label_col = load_uploaded_file(upload.name, data)
    except BulkFileError as error:
        st.session_state.pop("bulk", None)
        st.error(f"❌ {error}")
        st.stop()

    if message_col is None:
        st.warning("The message column could not be found automatically. Please choose it:")
        message_col = st.selectbox("Column with the SMS text", text_columns(raw))
    else:
        st.success(f"File read: {len(raw):,} rows · message column: “{message_col}”"
                   + (f" · label column: “{label_col}”" if label_col else ""))

    with st.expander("Preview the uploaded file"):
        st.dataframe(raw.head(10), hide_index=True)

    if st.button("Predict all messages", type="primary"):
        try:
            with st.spinner(f"Classifying messages with {bulk_model}…"):
                messages, info = prepare_messages(raw, message_col, label_col)
                result = predict_dataframe(models[bulk_model], messages)
            st.session_state["bulk"] = {"file": upload.name, "model": bulk_model, "result": result, "info": info}
        except BulkFileError as error:
            st.session_state.pop("bulk", None)
            st.error(f"❌ {error}")

    run = st.session_state.get("bulk")
    if run and run["file"] == upload.name:
        result, info = run["result"], run["info"]
        s = summarise(result)
        if run["model"] != bulk_model:
            st.info(f"Showing results from {run['model']}. Press “Predict all messages” again to use {bulk_model}.")
        cols = st.columns(5)
        cards = [(f"{s['total']:,}", "messages processed", "t-violet"), (f"{s['spam']:,}", "predicted spam", "t-orange"),
                 (f"{s['ham']:,}", "predicted ham", "t-blue"), (f"{s['spam_pct']}%", "spam share", "t-pink"),
                 (f"{s['ham_pct']}%", "ham share", "t-teal")]
        for col, (v, l, t) in zip(cols, cards):
            col.markdown(ui.stat(v, l, t), unsafe_allow_html=True)
        notes = []
        if info["empty_skipped"]:
            notes.append(f"{info['empty_skipped']} empty row(s) skipped")
        if info["truncated"]:
            notes.append(f"{info['truncated']} very long message(s) cut to 5,000 characters")
        if "agreement_pct" in s:
            notes.append(f"predictions agree with the file's labels for {s['agreement_pct']}% of messages")
        if notes:
            st.caption(" · ".join(notes).capitalize())

        chart_col, table_col = st.columns([1, 2.4])
        with chart_col:
            st.altair_chart(ui.bulk_split(s, 300), width="stretch")
        with table_col:
            show = st.segmented_control("Show", ["All", "Spam only", "Ham only"], default="All")
            view = result
            if show == "Spam only":
                view = result[result["Prediction"] == "Spam"]
            elif show == "Ham only":
                view = result[result["Prediction"] == "Ham"]
            score_col = [c for c in result.columns if c in ("Spam probability", "SVM decision value")][0]
            st.dataframe(view.style.map(lambda v: "color:#C2410C;font-weight:700" if v == "Spam"
                                        else ("color:#1D4ED8;font-weight:700" if v == "Ham" else ""), subset=["Prediction"]),
                         hide_index=True, height=380,
                         column_config={"SMS message": st.column_config.TextColumn(width="large"),
                                        score_col: st.column_config.NumberColumn(format="%.4f")})
        st.caption(PROB_NOTE if score_col == "Spam probability" else SVM_NOTE)
        st.download_button("⬇️ Download CSV report", to_csv_bytes(result), type="primary", mime="text/csv",
                           file_name=f"sms_predictions_{run['model'].lower().replace(' ', '_')}.csv")

# =====================================================================
# 4. DATASET ANALYTICS
# =====================================================================
elif page == PAGES[3]:
    st.title("📊 Dataset Analytics")
    if not eda:
        missing_results()
    html(f'<p class="section-intro">UCI SMS Spam Collection ({ui.esc(eda["file"])}). Exact duplicate messages are '
         f'removed before any analysis or training, exactly as in the training pipeline.</p>')
    cols = st.columns(5)
    cards = [(f"{eda['rows_raw']:,}", "messages in the file", "t-violet"),
             (f"{eda['duplicate_rows_removed']}", "duplicates removed", "t-pink"),
             (f"{eda['rows_clean']:,}", "unique messages", "t-blue"),
             (f"{eda['spam_pct']}%", f"spam ({eda['spam']:,})", "t-orange"),
             (f"{eda['missing_messages']}", "missing values", "t-teal")]
    for col, (v, l, t) in zip(cols, cards):
        col.markdown(ui.stat(v, l, t), unsafe_allow_html=True)
    st.write("")

    tabs = st.tabs(["Spam vs ham", "Message length", "Common words", "Spam clues", "Word clouds"])
    with tabs[0]:
        a, b = st.columns(2)
        unique = pd.DataFrame({"Class": ["Ham", "Spam"], "Messages": [eda["ham"], eda["spam"]]})
        a.altair_chart(ui.donut(unique, "Unique messages by class"), width="stretch")
        stages = pd.DataFrame({"Stage": ["Original file"] * 2 + ["Unique messages"] * 2,
                               "Class": ["Ham", "Spam"] * 2,
                               "Messages": [eda["raw_ham"], eda["raw_spam"], eda["ham"], eda["spam"]]})
        b.altair_chart(ui.class_bar(stages, "Original file vs after removing duplicates"), width="stretch")
        st.write(f"Only **{eda['spam_pct']}%** of unique messages are spam. A model that always answered *ham* "
                 f"would already be {eda['ham_pct']}% accurate, so precision and recall matter more than accuracy here.")
    with tabs[1]:
        lengths = dataset_lengths()
        st.altair_chart(ui.length_histogram(lengths), width="stretch")
        st.altair_chart(ui.length_box(lengths), width="stretch")
        lc = eda["length_chars"]
        table = pd.DataFrame({cls.title(): {"Mean": v["mean"], "Median": v["median"], "Min": v["min"], "Max": v["max"]}
                              for cls, v in lc.items()}).T
        st.dataframe(table, width="content")
        st.write(f"Spam is longer: median **{lc['spam']['median']:.0f}** characters against **{lc['ham']['median']:.0f}** "
                 "for ham. Spam packs an offer, a number and a call to action into one SMS, so it bunches up just "
                 "below the 160-character limit.")
    with tabs[2]:
        a, b = st.columns(2)
        spam_words, ham_words = read_csv("top_words_spam.csv"), read_csv("top_words_ham.csv")
        if spam_words is not None:
            a.altair_chart(ui.top_words(spam_words, "spam"), width="stretch")
        if ham_words is not None:
            b.altair_chart(ui.top_words(ham_words, "ham"), width="stretch")
        st.caption("Counted after cleaning and stop-word removal. Number, phone, money and link placeholders are shown "
                   "in the Spam clues tab.")
    with tabs[3]:
        clues = pd.DataFrame(eda["spam_clues"])
        st.altair_chart(ui.clue_chart(clues), width="stretch")
        st.write("Phone numbers and money symbols almost never appear in ham, which is why the cleaning step keeps them "
                 "as placeholder words instead of deleting them.")
    with tabs[4]:
        a, b = st.columns(2)
        with a:
            figure("eda_06_wordcloud_spam.png")
        with b:
            figure("eda_07_wordcloud_ham.png")

# =====================================================================
# 5. MODEL PERFORMANCE
# =====================================================================
elif page == PAGES[4]:
    st.title("🏆 Model Performance")
    if comparison is None or not best:
        missing_results()
    html(f'<p class="section-intro">All three models were trained on the same {best["train_messages"]:,} messages and '
         f'tested on the same {best["test_messages"]:,} unseen messages ({best["test_spam"]} spam). Values are read '
         f'from reports/model_comparison.csv.</p>')

    top = comparison.set_index("Model").loc[best["best_model"]]
    cols = st.columns(5)
    cards = [(best["best_model"], "recommended model", "t-violet"), (f"{top['Accuracy']:.2%}", "accuracy", "t-blue"),
             (f"{top['Precision']:.2%}", "precision", "t-teal"), (f"{top['Recall']:.2%}", "recall", "t-orange"),
             (f"{top['F1-score']:.4f}", "F1-score", "t-pink")]
    for col, (v, l, t) in zip(cols, cards):
        col.markdown(ui.stat(v, l, t), unsafe_allow_html=True)
    st.success(f"🏆 **{best['best_model']}** – {best.get('reason', '')}")
    st.caption(f"Selection rule: {best['selection_rule']}")

    st.subheader("Comparison table")
    table = comparison[["Model", "Accuracy", "Precision", "Recall", "F1-score", "TP", "FP", "FN", "TN",
                        "Training time (s)", "Prediction time per 1,000 msgs (ms)", "Chosen setting"]]
    st.dataframe(table.style.format({m: "{:.2%}" for m in ["Accuracy", "Precision", "Recall"]} |
                                    {"F1-score": "{:.4f}", "Training time (s)": "{:.3f}",
                                     "Prediction time per 1,000 msgs (ms)": "{:.1f}"})
                 .highlight_max(subset=METRICS, color="#E3DBFF"), hide_index=True)
    st.caption("TP = spam caught · FP = real messages wrongly flagged as spam · FN = spam missed · TN = ham correctly allowed")

    tabs = st.tabs(["All metrics", "Each metric", "Confusion matrices", "Errors", "Time", "Robustness"])
    with tabs[0]:
        st.altair_chart(ui.metric_bars(comparison, METRICS), width="stretch")
    with tabs[1]:
        a, b = st.columns(2)
        for i, m in enumerate(METRICS):
            (a if i % 2 == 0 else b).altair_chart(ui.single_metric(comparison, m), width="stretch")
    with tabs[2]:
        cols = st.columns(3)
        for col, (_, r) in zip(cols, comparison.iterrows()):
            col.altair_chart(ui.confusion(r), width="stretch")
        st.caption("Rows = actual class, columns = predicted class. Top-right = false positives, bottom-left = false negatives.")
    with tabs[3]:
        st.altair_chart(ui.error_bars(comparison), width="stretch")
    with tabs[4]:
        a, b = st.columns(2)
        a.altair_chart(ui.time_bars(comparison, "Training time (s)", "Training time (seconds)"), width="stretch")
        b.altair_chart(ui.time_bars(comparison, "Prediction time per 1,000 msgs (ms)", "Prediction time per 1,000 messages (ms)"),
                       width="stretch")
        st.caption("Measured on one computer when the models were evaluated; times differ between machines.")
    with tabs[5]:
        robust = read_csv("robustness_10_splits.csv")
        if robust is not None:
            st.altair_chart(ui.robustness_chart(robust, METRICS), width="stretch")
            st.dataframe(robust, hide_index=True)
        st.write("Training and testing were repeated on 10 different random splits. Where the bars overlap, the "
                 "difference between models is too small to call one clearly better.")

# =====================================================================
# 6. ABOUT PROJECT
# =====================================================================
else:
    st.title("ℹ️ About Project")
    html('<p class="section-intro">Comparative Analysis of Machine Learning Algorithms for SMS Spam Classification.</p>')
    sections = st.tabs(["Overview", "Data & preprocessing", "Models & evaluation", "Technology & workflow", "Limitations & future"])
    with sections[0]:
        st.markdown("""
#### Introduction
SMS spam – fake prizes, premium-rate numbers and phishing links – wastes time and enables fraud. This project
builds a machine-learning system that classifies SMS messages as **spam** or **ham** and compares three algorithms
to find the most reliable one.

#### Problem statement
Given the text of an SMS, classify it as spam or ham, and determine which of Multinomial Naive Bayes, Logistic
Regression and Linear SVM does this most reliably, measured by accuracy, precision, recall, F1-score and time.
Blocking a real message is treated as worse than missing one spam, so precision gets special attention.

#### Objectives
1. Explore the dataset: spam ratio, message length, common words.
2. Build a leakage-free preprocessing and TF-IDF pipeline.
3. Train the three models on identical data.
4. Compare them with several metrics, confusion matrices and timing.
5. Recommend a model and provide this application for single and bulk detection.
""")
    with sections[1]:
        rows = f"{eda['rows_raw']:,}" if eda else "5,574"
        st.markdown(f"""
#### Dataset
**SMS Spam Collection v.1** – {rows} English SMS messages labelled *ham* or *spam*, collected from a UK
complaints forum (Grumbletext), the NUS SMS Corpus (Singapore) and other public sources.
Source: Almeida, T. & Hidalgo, J. (2011), UCI Machine Learning Repository,
[doi.org/10.24432/C5CC84](https://doi.org/10.24432/C5CC84) – licence CC BY 4.0.

#### Data preprocessing
- Missing, empty and **exact duplicate** messages are removed before splitting, so no message is in both training and test data.
- Text is lower-cased and HTML codes and apostrophes are normalised.
- Links → `urltoken`, e-mails → `emailtoken`, £ $ € ₹ Rs → `currencytoken`, 5+ digit numbers → `phonetoken`,
  other numbers → `numtoken`. Spam clues are kept instead of deleted.
- Punctuation and emojis are removed; common stop words are dropped, except spam signals such as *call, now, free, please*.

#### TF-IDF feature extraction
Each message becomes a vector of TF-IDF weights: term frequency × inverse document frequency, so rare,
informative words count more than common ones. Settings: single words and word pairs (1–2 grams), terms seen in at
least 2 training messages, sublinear term frequency. The vectorizer is fitted **only on training data** inside a
scikit-learn Pipeline. The same saved pipeline is used for single messages and for bulk files.
""")
    with sections[2]:
        st.markdown("""
#### Machine learning algorithms
- **Multinomial Naive Bayes** – word probabilities per class combined with Bayes’ theorem; assumes words are independent.
- **Logistic Regression** – one weight per term; the weighted sum passes through the sigmoid to give a spam probability.
- **Linear SVM** – the hyperplane that separates spam and ham with the widest margin.

#### Training and evaluation
- Stratified 80/20 train–test split with a fixed random seed (42); the same split for all models.
- The main setting of each model (α for Naive Bayes, C for LR and SVM) is chosen by 5-fold cross-validation on the training set.
- Evaluation on the untouched test set: accuracy, precision, recall, F1-score, confusion matrix, training and prediction time.
- Robustness check: the whole procedure repeated on 10 random splits.
- Best model: highest test F1 → if tied, higher precision → if still tied, higher mean F1 over the 10 splits.
""")
    with sections[3]:
        st.markdown("""
#### Technology stack
| Purpose | Technology |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Machine learning, TF-IDF, metrics | Scikit-learn |
| Charts | Matplotlib, Seaborn, WordCloud (report figures); Altair (interactive charts in this app) |
| Saving models | Joblib |
| Reading Excel uploads | openpyxl |
| Web application | Streamlit |
| Version control | Git and GitHub |

#### System workflow
""")
        st.image(str(ROOT_DIR / "docs" / "architecture.png"), width="stretch",
                 caption="Training pipeline (A) and prediction path used by this app (B)")
    with sections[4]:
        st.markdown("""
#### Limitations
- The data is English SMS from around 2011, mostly from the UK and Singapore. Modern spam (delivery and UPI/bank
  scams, Hinglish) is under-represented, so some real messages are misjudged.
- Genuine bank alerts with amounts and account numbers can be flagged as spam.
- Spam wording changes over time, so a real filter would need regular retraining.
- No model is 100% accurate. This is an academic prototype, **not a production spam filter**.

#### Future enhancements
- Train on recent Indian and Hinglish SMS data; add regional languages.
- Tune the decision threshold for even higher precision; add character n-grams for disguised words.
- Compare with transformer models such as DistilBERT.
- Offer the model as an API or mobile app with user feedback for retraining.
""")
