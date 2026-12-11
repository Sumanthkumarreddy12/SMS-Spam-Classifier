# Project Guide – SMS Spam Classification (read this first)

This guide explains **what** we built, **why**, and **how to run and explain it**. Sections:

1. Faculty requirements → what we deliver
2. Final scope and improvements over the reference repo
3. Seven-day roadmap + checklist
4. Software and setup on Windows (exact commands)
5. Git & GitHub
6. Stage 1 – problem understanding (problem statement, abstract, objectives …)
7. Design – architecture, data flow, data structures (DSA), algorithms
8. Preprocessing and TF-IDF explained
9. The three algorithms explained
10. Evaluation metrics explained (formulas + example)
11. How to read every chart
12. Testing strategy
13. Common errors and fixes
14. Viva questions and answers

---

## 1. Faculty requirements → what we deliver

| Faculty asks for | Where it is in the project |
|---|---|
| Spam ratio | `src/eda.py` → `eda_01`, `eda_02` charts, `reports/eda_summary.json` |
| Common words | `eda_05_top_words.png`, word clouds, `top_words_*.csv`, `eda_08_spam_clues.png` |
| Message length | `eda_03`, `eda_04` charts, length table in the app |
| Compare 3 classifiers on precision, recall, accuracy | `src/evaluation.py` → `reports/model_comparison.csv` (+ F1, confusion matrix, time) |
| Trained models | `models/*.joblib` |
| Comparison table | `reports/model_comparison.csv`, app page 3, README |
| Short report: which model is best and why | `reports/final_report.pdf` (§16.5) + README §5 |

| Evaluation criterion | How we meet it |
|---|---|
| 1. Analysis and findings | EDA notebook + 8 charts + written findings (§11) |
| 2. Design (data structures, algorithms) | `docs/architecture.png`, §7 of this guide |
| 3. Working code on GitHub | Modular `src/`, `run_all.py`, daily commits (§5) |
| 4. Testing and comparison of results | 54 pytest tests, 12 manual cases, comparison table, 10-split robustness check |
| 5. Report and presentation | `reports/final_report.docx/.pdf`, `docs/presentation.pptx`, `docs/presentation_script.md` |

Note: the reference images (project list, criteria, one-week plan) were described in the master
prompt but were not attached; the requirements above are taken from that description.

## 2. Final scope and improvements

**Scope:** binary classification of English SMS messages (ham / spam) with three classical ML
models on TF-IDF features, plus a demo app. Not in scope: e-mail, other languages, deep learning,
deployment as a real filter.

**What we studied in the reference repo (Amnair0236/Spam-Detection) and what we do differently:**

| Reference repo | Our project | Why it matters |
|---|---|---|
| TF-IDF fitted on **all** data, then split | TF-IDF inside a Pipeline, fitted on training data only | Avoids data leakage – honest test scores |
| Duplicates kept (403 copies) | Duplicates removed before splitting | Same message in train and test inflates scores |
| Split not stratified | Stratified split | Train and test keep the same spam % |
| Cleaning deletes all digits/symbols + stemming | Numbers, phones, money, links → placeholder words | Keeps the strongest spam clues |
| Default settings, no tuning | 5-fold CV on train set picks α / C for every model | Fair comparison |
| Pie chart with hard-coded counts | All statistics computed from the file | No fabricated numbers |
| No timing, no confusion-matrix charts | Training/prediction time, 3 confusion matrices, misclassified list | Required by faculty |
| One split only | 10-split robustness check | Shows whether a "winner" is real |
| Test files are print scripts / empty | 54 real pytest tests + 12-case testing table | Testing criterion |
| Single-page app showing one model | 6-page app: single and bulk (file upload) detection, all three models compared | Demo + analysis in one place |

## 3. Seven-day roadmap

| Day | Faculty stage | Tasks | Done when |
|---|---|---|---|
| 1 | Understand the problem | Read this guide §6, install Python/VS Code/Git, create venv, download dataset, create GitHub repo, first commit | `python -m src.data_loader` prints the row count |
| 2 | Analyse & design | Run `python -m src.eda` and the notebook; write findings; study `architecture.png` and §7 | 8 charts in `reports/figures` |
| 3 | Build | Read `preprocessing.py` and `train.py`; run `python -m src.train`; commit | 3 files in `models/` |
| 4 | Test & compare | `python -m src.evaluation`, `python -m src.test_cases`, `python -m pytest -v`, run app, take screenshots | comparison table + test table filled with **your** numbers |
| 5 | Report & present | Update README results, final report, slides, rehearse 5-min demo | everything in §1 ticked |
| 6–7 | Buffer | Fix issues, practise viva (§14), team rehearsal | — |

**Checklist** (tick as you go)
- [ ] Python, VS Code, Git installed · [ ] venv + requirements · [ ] `SMSSpamCollection` in `data/`
- [ ] EDA run, findings written · [ ] models trained · [ ] evaluation + robustness run
- [ ] test cases + pytest run · [ ] app works + screenshots · [ ] README results updated
- [ ] GitHub pushed (commits on several days) · [ ] report · [ ] slides · [ ] script · [ ] viva practice

## 4. Software and setup on Windows

**Install (once):**
1. **Python 3.12** – https://www.python.org/downloads/ → run the installer → tick **"Add python.exe to PATH"** → Install.
2. **VS Code** – https://code.visualstudio.com → install the **Python** and **Jupyter** extensions (Extensions icon, left bar).
3. **Git** – https://git-scm.com/download/win → accept defaults.

**Check** (open PowerShell: Start menu → type *PowerShell*):
```powershell
py --list            # should show 3.12
python --version
git --version
```

**Project setup:**
```powershell
cd $HOME\Desktop
# unzip the project here so you have Desktop\SMS-Spam-Classifier
cd SMS-Spam-Classifier
code .                                   # opens VS Code in this folder
```
In VS Code open a terminal (**Terminal → New Terminal**) and run:
```powershell
py -3.12 -m venv .venv                   # create virtual environment (a private copy of Python)
.\.venv\Scripts\Activate.ps1             # activate it – prompt now starts with (.venv)
python -m pip install --upgrade pip
pip install -r requirements.txt          # 2–5 minutes
```
If activation fails with *"running scripts is disabled"*:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
Then press **Ctrl+Shift+P → Python: Select Interpreter → .venv**.

**Dataset:** see `data/README.md` (two PowerShell lines download + extract it).

**Run everything:**
```powershell
python -m src.data_loader     # check the dataset is read
python run_all.py             # EDA, training, evaluation, test cases
python -m pytest -v           # 54 automated tests
streamlit run app.py          # browser opens at http://localhost:8501 ; Ctrl+C to stop
```
The notebook: open `notebooks/exploratory_analysis.ipynb` in VS Code → choose kernel `.venv` → **Run All**.

## 5. Git & GitHub

1. Create an account at https://github.com → **New repository** → name `SMS-Spam-Classifier` →
   Public → do **not** add a README (we have one) → **Create**.
2. In the VS Code terminal (project folder):
```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git init
git add .
git status                      # check: no .venv, no __pycache__
git commit -m "Day 1: project structure, data loader, dataset README"
git branch -M main
git remote add origin https://github.com/<your-username>/SMS-Spam-Classifier.git
git push -u origin main         # a browser window asks you to sign in the first time
```
3. Every day after work:
```powershell
git add .
git commit -m "Day 3: training pipeline for NB, LR and SVM"
git push
```
Commit on several different days – faculty look at the history. Each team member should commit their own part.
`.gitignore` already keeps out `.venv`, caches and secrets. The UCI file may be committed (CC BY 4.0, cite it).

## 6. Stage 1 – Problem understanding

**What is SMS spam?** Unwanted text messages sent in bulk – adverts, fake prizes, premium-rate
numbers, phishing links that steal bank details. **Ham** = normal, wanted messages.

**Why it matters:** spam wastes time, costs money (premium numbers) and enables fraud. Manual
filtering is impossible at scale and fixed keyword rules are easy for spammers to dodge.

**Why machine learning?** Instead of writing rules by hand, the model learns which words and
patterns separate spam from ham from thousands of labelled examples, and can be retrained when
spam changes.

**Why compare three classifiers?** Different algorithms make different assumptions. Comparing
them on the same data and metrics shows which one suits short text best, and teaches the
trade-offs (accuracy vs false alarms vs speed).

**Problem statement:** *Given the text of an SMS message, automatically classify it as spam or
ham, and determine which of three machine learning algorithms – Multinomial Naive Bayes,
Logistic Regression and Linear SVM – classifies SMS messages most reliably, measured by
accuracy, precision, recall, F1-score and computation time on the UCI SMS Spam Collection.*

**Abstract:** Unsolicited SMS messages are a common channel for
advertising and fraud. This project analyses the UCI SMS Spam Collection (5,574 English messages)
and compares three supervised learning algorithms for spam detection. After removing duplicate
messages, the text is normalised with a cleaning step that preserves spam indicators such as links,
phone numbers and currency symbols, and converted to TF-IDF features. Multinomial Naive Bayes,
Logistic Regression and a Linear Support Vector Machine are trained on the same stratified 80/20
split, with hyper-parameters chosen by 5-fold cross-validation on the training data. On the
held-out test set all models exceed 98% accuracy; Logistic Regression and Linear SVM tie at 99.03%
accuracy, 99.19% precision and an F1-score of 0.961, while Naive Bayes reaches 0.935 because of more false
alarms. A repeated-split analysis over 10 random splits favours Linear SVM (mean F1 0.946) by a small margin. The best model
is deployed in a Streamlit web application for interactive testing.

**Objectives**
1. Explore the dataset: spam ratio, message length, frequent words.
2. Build a leakage-free text preprocessing and TF-IDF pipeline.
3. Train NB, LR and SVM on identical data.
4. Compare them with accuracy, precision, recall, F1, confusion matrix and time.
5. Recommend a model with evidence.
6. Provide a demo application and documented, tested code on GitHub.

**Existing system:** manual deleting, operator blocklists of numbers, and keyword rules ("free",
"win"). Problems: spammers change numbers and spelling; rules give many false alarms; no learning.

**Proposed system:** a learned text classifier – messages are cleaned, turned into TF-IDF vectors
and classified by a trained model; three algorithms are evaluated and the best is used in an app.

**Advantages:** learns from data instead of hand-written rules; measurable performance; fast
(milliseconds per message); easy to retrain; transparent comparison of algorithms.

**Expected outcome:** a trained, saved model with high precision (few real messages blocked), a
comparison table, charts, a working app and a report.

**Scope & limitations:** English SMS only, data from ~2011, binary labels, academic prototype.

## 7. Design

### 7.1 System architecture
See `docs/architecture.png`. Two parts:
- **A. Training & evaluation (offline):** dataset → loader → EDA → stratified split → pipeline fit → evaluation → saved models and reports.
- **B. Prediction (online, in the app):** user text → validation → cleaning → TF-IDF transform → model → Spam/Ham.

### 7.2 Data flow diagram (level 1)
```mermaid
flowchart LR
    U[User] -->|SMS text| A[Streamlit app]
    D[(SMSSpamCollection)] --> L[data_loader] --> E[eda] --> R[(reports/)]
    L --> T[train: split + pipelines] --> M[(models/*.joblib)]
    M --> V[evaluation] --> R
    A -->|validate, clean, TF-IDF| M
    M -->|Spam / Ham + score| A
    R -->|tables & charts| A
```

### 7.3 ML workflow
`load → clean records (missing, duplicates) → stratified 80/20 split → [clean_text → TF-IDF → classifier]
→ 5-fold CV on train picks α / C → refit on whole train set → save → predict test set → metrics → choose best by F1`

### 7.4 Data structures used (DSA)

| Structure | Where | Why |
|---|---|---|
| **List** | `data_loader` collects `(label, message)` tuples line by line; token lists in `tokenize()` | Ordered, append in O(1) |
| **Tuple** | each row `(label, message)`; `TEST_CASES` | Fixed, read-only records |
| **Dictionary (hash map)** | `MODEL_FILES` name → file; results per model; JSON summaries | O(1) average lookup by key |
| **Set** | `STOP_WORDS` check, `VALID_LABELS` | Membership test `word in set` is O(1) average (a list would be O(n)) |
| **Counter** (dict subclass) | word frequencies in `eda.py` | Counting words in one pass, `most_common(k)` |
| **DataFrame** | whole dataset, comparison table | Column operations, grouping, filtering |
| **Vocabulary mapping** | `TfidfVectorizer.vocabulary_` = dict {word → column index} | Converting a word to its feature column is a hash lookup |
| **Sparse matrix (CSR)** | output of TF-IDF | Each message uses ~10 of ~5,700 words; storing only non-zeros saves >99% memory |
| **NumPy array** | labels, confusion matrix | Fast numeric operations |

**Hashing in this project:** the vocabulary, stop-word set and Counter are all hash tables. When a
new SMS arrives, every word is looked up in `vocabulary_` in O(1) average time, so transforming a
message costs O(number of words in the message), not O(vocabulary size).

**Sparse matrix in one picture:** the training matrix is about 4,135 rows × 5,700 columns ≈ 23.6 million
cells, but only tens of thousands are non-zero. CSR format stores three arrays: the non-zero values,
their column indices and where each row starts.

### 7.5 Algorithms used
- Regex-based text normalisation (linear in message length)
- TF-IDF weighting
- Stratified sampling (train/test split, k-fold CV)
- Grid search over one hyper-parameter
- Multinomial Naive Bayes, Logistic Regression (liblinear), Linear SVM (liblinear)
- Sorting/ranking (top-k words, best model)

## 8. Preprocessing and TF-IDF

**Cleaning steps (`clean_text`)**, with the reason for each:
1. HTML codes → characters (`&lt;` → `<`) – the dataset contains such codes.
2. Lowercase – "FREE" and "free" are the same word.
3. Remove apostrophes – "don't" → "dont" (one token, not "don" + "t").
4. Links → `urltoken`, e-mails → `emailtoken`, £/$/€/₹/Rs → `currencytoken`, 5+ digit numbers → `phonetoken`, other numbers → `numtoken` – keeps the *fact* that the message has a link/number/price, which is a strong spam signal, without memorising each number.
5. Remove remaining punctuation and emojis, collapse spaces.
6. Stop words removed inside TF-IDF – but **not** "call", "now", "free", "please", which are spam signals.
We do **not** stem words: it adds a dependency and made no meaningful difference for this short-text task; keeping whole words also makes the word charts easier to read.

**Data leakage** = information from the test set influencing training. Cleaning is per message (learns
nothing), and the vectorizer is inside the Pipeline, so it learns the vocabulary/IDF only from training data.

**TF-IDF**
- TF (term frequency) = how often a word appears in this message.
- IDF (inverse document frequency) = log((1 + N) / (1 + df)) + 1, where N = number of messages and
  df = number of messages containing the word. Rare words get high IDF, common words low.
- TF-IDF = TF × IDF, then each message vector is scaled to length 1.
- Example: "call" appears in many spam messages → moderate IDF; "the" appears everywhere → removed as stop word; "prize" is rare and spam-specific → high weight.
- **Vocabulary** = the list of all words/word-pairs kept after fitting (about 5,700 here).
- **Parameters:** `ngram_range=(1,2)` (word pairs like "call now"), `min_df=2` (drop words seen once), `sublinear_tf=True` (1 + log(tf), so repetition doesn't dominate).

## 9. The three algorithms

**Multinomial Naive Bayes** – For each class it learns P(word | class) from word frequencies and the
prior P(class). For a new message it computes P(class) × Π P(word | class) for spam and ham and picks the
larger (Bayes' theorem). "Naive" = assumes words are independent. α (smoothing) avoids zero probabilities
for unseen words. *Pros:* extremely fast, works with little data, good for word counts. *Cons:*
independence assumption is unrealistic; probabilities are often over-confident.

**Logistic Regression** – Learns a weight per word. Score z = w·x + b; probability = sigmoid(z) = 1/(1+e^-z);
spam if probability ≥ 0.5. Trained by minimising log-loss; C controls regularisation (large C = less
regularisation). *Pros:* gives probabilities, weights are interpretable. *Cons:* linear boundary only;
needs tuning of C.

**Linear SVM** – Finds the **hyperplane** w·x + b = 0 that separates the two classes with the largest
**margin** (distance to the nearest training points, the *support vectors*). C trades a wide margin
against misclassified training points. *Why good for text:* thousands of sparse features make classes
nearly linearly separable. *Pros:* strong on high-dimensional data. *Cons:* no probabilities by default
(we show the decision value), less interpretable.

## 10. Evaluation metrics (spam = positive class)

|  | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | TN | FP (real message blocked!) |
| **Actual spam** | FN (spam got through) | TP |

- **Accuracy** = (TP + TN) / total – overall % correct. Misleading on imbalanced data.
- **Precision** = TP / (TP + FP) – of the messages we flagged as spam, how many really were spam. High precision = few real messages lost.
- **Recall** = TP / (TP + FN) – of all spam, how much we caught.
- **F1-score** = 2 × P × R / (P + R) – one number balancing both.

**Example** with our Linear SVM confusion matrix (TN 903, FP 1, FN 9, TP 122):
accuracy = (122+903)/1035 = 99.03%; precision = 122/123 = 99.19%; recall = 122/131 = 93.13%;
F1 = 2×0.9919×0.9313/(0.9919+0.9313) = 96.06%.

**Why precision matters most here:** losing a real message (OTP, a family message) is worse than seeing
one spam. That is why the best-model rule breaks F1 ties with precision.

**Why accuracy alone is not enough:** a "model" that always says ham would score ≈87% accuracy and 0% recall.

## 11. How to read each chart
- **eda_01 / eda_02** – class counts and %: dataset is imbalanced (~13% spam).
- **eda_03 / eda_04** – length: spam is longer (median 148 vs 53 characters) and peaks near 160 (SMS limit).
- **eda_05** – top words: spam = call, free, txt, claim, prize, cash; ham = conversational words.
- **eda_08** – clues: phone numbers appear in ~73% of spam but ~0.1% of ham; money symbols ~33% vs 0.4%.
- **eda_06 / eda_07** – word clouds: same story visually.
- **cmp_accuracy / precision / recall / f1score / all_metrics** – model comparison; note the y-axis starts above 0 to show small differences.
- **cmp_confusion_matrices** – where each model makes mistakes (FP top-right, FN bottom-left).
- **cmp_time** – all models train in a fraction of a second on this dataset.
- **cmp_robustness** – overlapping error bars = no clear winner across splits.

## 12. Testing strategy
1. **Automated tests** (`python -m pytest -v`, 54 tests): cleaning rules, both dataset formats, missing dataset file, duplicate removal, missing model files, invalid/empty input, model loading, obvious spam/ham, special characters; bulk files (TXT, CSV, XLSX, empty file, invalid format, file too large, broken Excel, missing message column, column chosen by the user, bulk = single predictions for all 3 models, CSV report); Streamlit app (every page loads, no winter-term text, manual detection with each model, empty input, Clear button, unknown-word warning).
2. **Manual test cases** (`python -m src.test_cases` → `reports/test_cases.csv`): 12 cases with the expected result written before running; actual results from all 3 models.
3. **Browser tests** of Bulk SMS Detection: uploading the sample TXT, CSV and XLSX files, an empty file, a PDF (rejected), a CSV without a text column (clear error) and a CSV whose message column must be chosen; downloading the CSV report.
4. **Model evaluation**: held-out test set + 10-split robustness.

In our run, two cases did not pass and they are reported as findings:
TC05 (a genuine bank credit alert was called spam by all models – numbers + money symbol look like 2011-style
spam) and TC06 (a modern parcel-scam link was missed by NB and LR – such scams are rare in the 2011 data).

## 13. Common errors and fixes
| Error | Fix |
|---|---|
| `python` not recognised | Reinstall Python with "Add to PATH", or use `py` |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project folder, use `python -m src.train` (with `-m`) |
| `ModuleNotFoundError: sklearn` etc. | venv not active → `.\.venv\Scripts\Activate.ps1`, then `pip install -r requirements.txt` |
| `FileNotFoundError: No dataset found` | Put `SMSSpamCollection` in `data/` |
| App says models not found | `python -m src.train` then restart the app |
| `streamlit` not recognised | venv not active, or use `python -m streamlit run app.py` |
| pip install fails on a package | Check `py --list` shows 3.12; upgrade pip; delete `.venv` and recreate |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |

## 14. Viva questions and answers
1. **Why SMS and not e-mail?** The given dataset (UCI SMS Spam Collection) contains SMS messages, so the technically correct scope is SMS.
2. **How big is the dataset?** 5,574 messages (4,827 ham, 747 spam = 13.4%). After removing 403 duplicates: 5,171 unique messages, 12.63% spam.
3. **Why remove duplicates?** Copies in both train and test let the model "remember" answers – inflated scores (leakage).
4. **What is data leakage and how did you avoid it?** Test information reaching training. Vectorizer fitted only on the training set via Pipeline; duplicates removed before splitting; CV only on training data.
5. **Why stratified split?** Keeps ~13% spam in both sets so test results represent the real ratio.
6. **What is TF-IDF?** Word weight = frequency in the message × rarity across messages.
7. **Why not just count words?** Common words would dominate; IDF down-weights them.
8. **Why keep numbers and links?** They are the strongest spam signals (phone numbers in ~73% of spam).
9. **What is a sparse matrix?** A matrix storing only non-zero values; our TF-IDF matrix is >99% zeros.
10. **Which data structures did you use and why?** See §7.4 – sets/dicts for O(1) lookups, Counter for frequencies, CSR sparse matrix for features.
11. **Explain Naive Bayes.** Bayes' theorem with word-independence assumption; multiply word probabilities per class.
12. **Explain the sigmoid.** Maps any number to (0,1) so the output can be read as a probability.
13. **What is the margin in SVM?** Distance between the hyperplane and the closest points; wider margin generalises better.
14. **Why LinearSVC and not SVC with RBF kernel?** Text is high-dimensional and nearly linearly separable; linear is much faster and works as well.
15. **What do α and C do?** α = Naive Bayes smoothing; C = inverse regularisation strength in LR/SVM. Chosen by 5-fold CV on training data.
16. **Why is accuracy not enough?** Imbalanced data – always-ham gives ~87% accuracy.
17. **Precision vs recall – which matters more?** Precision, because blocking a real message is costlier than letting one spam through.
18. **Which model is best and why?** Linear SVM. On the test set LR and SVM tied (99.03% accuracy, 99.19% precision, F1 0.9606, only 1 false positive) and beat Naive Bayes (8 false positives). The tie was broken by the 10-split check, where SVM had the highest mean F1 (0.946) and the lowest variation. The gap to LR is tiny, so either is a good choice.
19. **Is the model 100% accurate?** No – show the confusion matrix and the failed test cases.
20. **Why did the genuine bank alert fail?** The 2011 training data has spam full of numbers and £ signs and no modern bank alerts; the model learned "money + numbers = spam".
21. **How would you improve it?** More recent and Indian SMS data, Hinglish handling, character n-grams, threshold tuning for precision, periodic retraining, transformer models (e.g. DistilBERT).
22. **What is cross-validation?** Split the training set into 5 parts, train on 4, validate on 1, rotate, average.
23. **How does bulk detection work?** The file is read (TXT lines, or the message column of a CSV/Excel sheet), empty rows are skipped, and the whole list goes through the *same saved pipeline* (cleaning → TF-IDF → model) with one `predict` call. No model is retrained for uploads; a test checks that bulk and single predictions are identical.
24. **Is the spam probability a real confidence?** It is the model's own estimate and has not been calibrated, so we show it as a score. Linear SVM gives a decision value instead (above 0 = spam).
25. **Why save models with joblib?** Efficient for objects with large NumPy arrays; the app loads them instead of retraining.
26. **What does the Pipeline do?** Chains cleaning + TF-IDF + classifier so training and prediction use identical steps.
27. **What did you take from the reference repo?** Only the idea of the overall flow; we found and fixed its leakage, duplicates and missing evaluation (see §2) and wrote our own code.
