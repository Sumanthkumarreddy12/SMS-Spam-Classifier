# Comparative Analysis of Machine Learning Algorithms for SMS Spam Classification

A complete, reproducible project that **analyses the UCI SMS Spam Collection**, trains
**Multinomial Naive Bayes, Logistic Regression and a Linear SVM** on the same data split,
compares them with accuracy, precision, recall, F1-score, confusion matrices and timing,
and provides a **Streamlit app** for live predictions.



![Architecture](docs/architecture.png)

---

## 1. Features
- Dataset loader for the **original UCI tab-separated file** (with a CSV fallback), with missing-value and duplicate checks
- Exploratory data analysis: spam ratio, message length, common words, spam "clues", word clouds (8 charts, all computed from the file)
- Text cleaning that **keeps spam evidence**: links, phone numbers, money symbols and numbers become placeholder words instead of being deleted
- TF-IDF (unigrams + bigrams) inside a scikit-learn **Pipeline** → the vectorizer is fitted on training data only (no leakage)
- **Duplicates removed before splitting** so identical messages cannot sit in both train and test sets
- Fair comparison: same stratified split, each model's main setting chosen by 5-fold CV on the training set
- Evaluation: accuracy, precision, recall, F1, confusion matrices, training & prediction time, misclassified messages
- **Robustness check** over 10 random splits (mean ± std) so we do not over-claim a winner
- 12 manual test cases + 54 automated `pytest` tests (pipeline, bulk files, Streamlit app)
- 6-page Streamlit app with a purple-blue theme: Home · Spam Detection · **Bulk SMS Detection** · Dataset Analytics · Model Performance · About Project
- **Bulk SMS Detection**: upload a TXT, CSV or Excel file (drag-and-drop or browse), pick a model, see every prediction with summary cards and a chart, download a CSV report. It uses the same saved pipelines as single messages – nothing is retrained

## 2. Project structure
```
SMS-Spam-Classifier/
├── app.py                     Streamlit application (6 pages)
├── run_all.py                 Runs EDA → training → evaluation → test cases
├── requirements.txt           Library versions
├── .gitignore                 Files Git must not upload
├── .streamlit/config.toml     App theme, usage statistics off
├── data/
│   ├── README.md              How to download the dataset + citation
│   ├── SMSSpamCollection      Official UCI data file (CC BY 4.0)
│   └── readme                 Original UCI readme
├── notebooks/
│   └── exploratory_analysis.ipynb   Step-by-step EDA with outputs
├── src/
│   ├── config.py              All paths and settings in one place
│   ├── data_loader.py         Read the UCI file, remove missing/empty/duplicate rows
│   ├── preprocessing.py       clean_text(), stop words, tokenize()
│   ├── eda.py                 Statistics + EDA charts
│   ├── train.py               Split, TF-IDF pipelines, CV tuning, train, save models
│   ├── evaluation.py          Metrics, comparison table, charts, robustness check
│   ├── predict.py             Load models, validate input, predict (single + batch)
│   ├── bulk.py                Bulk detection: read TXT/CSV/XLSX, find message column, validate, CSV report
│   ├── ui.py                  App theme (CSS), cards and Altair charts
│   └── test_cases.py          The 12 manual test cases → reports/test_cases.csv
├── tests/                     pytest tests (preprocessing, loader, prediction, bulk files, app)
├── samples/                   Sample TXT / CSV / XLSX files for Bulk SMS Detection
├── models/                    Saved pipelines (*.joblib) – created by src/train.py
├── reports/
│   ├── figures/               All charts (PNG)
│   ├── eda_summary.json       Dataset statistics
│   ├── model_comparison.csv   THE comparison table
│   ├── robustness_10_splits.csv
│   ├── test_cases.csv         Testing table
│   ├── misclassified_messages.csv
│   ├── final_report.docx      Final academic report (editable)
│   └── final_report.pdf       Final academic report (PDF)
├── screenshots/               App screenshots for this README / the report
└── docs/
    ├── PROJECT_GUIDE.md       Full guide: setup, design, DSA, metrics, viva Q&A
    ├── presentation.pptx      9-slide presentation with speaker notes
    ├── presentation_script.md Five-minute script with timings
    ├── architecture.png       System architecture diagram
    └── make_architecture.py   Script that draws the diagram
```

## 3. Installation (Windows, PowerShell)
```powershell
cd $HOME\Desktop\SMS-Spam-Classifier
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Then download the dataset as described in [`data/README.md`](data/README.md).

## 4. How to run
```powershell
python run_all.py            # EDA + training + evaluation + test cases (about 1 minute)
python -m pytest -v          # automated tests
streamlit run app.py         # opens http://localhost:8501
```
If you installed the requirements before the bulk-upload feature was added, run `pip install openpyxl==3.1.5`
once (needed to read Excel files). Sample upload files are in `samples/`.
Individual steps: `python -m src.eda`, `python -m src.train`, `python -m src.evaluation`,
`python -m src.test_cases`, `python -m src.predict "your message"`.

## 5. Results
Produced by `python run_all.py` on the official UCI file `SMSSpamCollection`
(5,574 messages → 403 exact duplicates removed → 5,171 unique; stratified split: 4,136 train / 1,035 test, 131 spam in test).

| Model (setting chosen by 5-fold CV) | Accuracy | Precision | Recall | F1-score | False positives | False negatives | Train time (s) |
|---|---|---|---|---|---|---|---|
| Multinomial Naive Bayes (α=0.05) | 98.36% | 93.85% | 93.13% | 93.49% | 8 | 9 | 0.12 |
| Logistic Regression (C=100) | 99.03% | 99.19% | 93.13% | 96.06% | 1 | 9 | 0.13 |
| **Linear SVM (C=1)** | **99.03%** | **99.19%** | **93.13%** | **96.06%** | **1** | **9** | 0.13 |

Robustness – 10 different random splits, F1 mean ± std:
NB 0.942 ± 0.018 · LR 0.945 ± 0.014 · **SVM 0.946 ± 0.011**

**Which model works best and why**
- Logistic Regression and Linear SVM made *exactly the same* predictions on the test set: only **1 real message
  wrongly flagged** and 9 spam messages missed. Naive Bayes caught the same amount of spam but blocked **8**
  real messages, so its precision is clearly lower.
- To break the LR/SVM tie we used the 10-split check: Linear SVM has the highest mean F1 **and** the smallest
  variation, so it is the recommended model. The margin over Logistic Regression is very small – both are
  excellent choices; Naive Bayes is the fastest and simplest but produces more false alarms.
- Why linear models win: TF-IDF gives ~5,800 sparse features, and spam/ham are almost linearly separable in this
  space. LR and SVM learn a weight for every word *jointly*, while Naive Bayes treats words as independent, so words
  that are common in both classes mislead it more often – e.g. NB flagged the real messages "Are you free now?can i call now?" and "I am waiting machan. Call me once you free."
- All three models miss the same kind of spam: messages with no number, link or typical spam words
  (e.g. adverts written like normal chat). Times are a fraction of a second for all models on this dataset.

Full numbers: `reports/model_comparison.csv`, `reports/robustness_10_splits.csv`, `reports/test_cases.csv`.
Results reported by the reference repository use a different pipeline (vectorizer fitted before splitting, no
duplicate removal) and are **not** comparable; none of them are reused here.

## 6. Screenshots
| Home | Spam detection | Bulk SMS detection |
|---|---|---|
| ![](screenshots/01_home.png) | ![](screenshots/04_spam_prediction.png) | ![](screenshots/06_bulk_detection.png) |

| Dataset analytics | Model performance | About |
|---|---|---|
| ![](screenshots/02_dataset_analysis.png) | ![](screenshots/03_model_comparison.png) | ![](screenshots/07_about.png) |

## 7. Limitations
- English SMS collected around 2011 (mostly UK/Singapore); modern scams, UPI/bank alerts and Hinglish are under-represented.
- Genuine bank alerts with amounts can be flagged as spam (see test case TC05).
- Not 100% accurate and **not a production spam filter** – an academic prototype.
- Spam wording changes over time, so a real filter would need regular retraining.

## 8. Dataset citation & acknowledgement
Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CC84 (CC BY 4.0)

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam
filtering: new collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering
(DocEng '11)*, 259–262.

Reference project studied for learning (not copied): https://github.com/Amnair0236/Spam-Detection

## 9. Team
*Add names, roll numbers and who did what.*
