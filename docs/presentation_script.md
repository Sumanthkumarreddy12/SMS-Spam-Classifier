# Five-minute presentation script

Slides: `docs/presentation.pptx` (9 slides, these notes are also in each slide's speaker notes).
Total ≈ 5 minutes (about 650 spoken words + 60–75 s demo). Split the slides between team members.
Before you start: run `streamlit run app.py` and keep the browser tab open.

| Slide | Time | Speaker |
|---|---|---|
| 1 Title | 0:00–0:15 | Member 1 |
| 2 Problem & objectives | 0:15–0:45 | Member 1 |
| 3 Dataset & analysis | 0:45–1:30 | Member 2 |
| 4 Architecture | 1:30–2:05 | Member 2 |
| 5 Algorithms | 2:05–2:35 | Member 3 |
| 6 Results | 2:35–3:30 | Member 3 |
| 7 Demo | 3:30–4:30 | Member 4 |
| 8 Conclusion | 4:30–4:55 | Member 4 |
| 9 References / thanks | 4:55–5:00 | Member 4 |

---

**Slide 1 – Title (15 s)**
"Good morning. We are [names]. Our project compares three machine learning algorithms for detecting SMS spam: Naive Bayes, Logistic Regression and a Linear Support Vector Machine. In five minutes we will show the data, our design, the results and a live demo."

**Slide 2 – Problem and objectives (30 s)**
"SMS spam means fake prizes, premium-rate numbers and phishing links. Our goal is to classify every message as spam or ham, which means a normal message, and to find out which of three algorithms does this most reliably. Blocking a real message, like an OTP or a message from family, is worse than letting one spam through, so we pay special attention to precision. Our five objectives are on the right."

**Slide 3 – Dataset and analysis (45 s)**
"We used the official UCI SMS Spam Collection: 5,574 English messages, 747 of them spam. We removed 403 exact duplicates so the same message can't be in both the training and the test data. Only about 13 percent is spam, so accuracy alone would be misleading. Spam is much longer: the median is 148 characters against 53. The chart shows our key finding: 73 percent of spam contains a phone number, but almost no ham does. That's why our cleaning keeps numbers, links and money symbols instead of deleting them."

**Slide 4 – Methodology and architecture (35 s)**
"The top row is training. We load the file into a DataFrame, remove duplicates, analyse it and make a stratified 80/20 split. Each model is a pipeline: our cleaning function, then TF-IDF, then the classifier, so the vocabulary is learned only from training data. That means no data leakage. The bottom row is what happens in the app for every message. For the design criterion: the vocabulary is a dictionary from word to column, stop words are a set for constant-time lookup, and the features are a sparse matrix because more than 99 percent of the values are zero."

**Slide 5 – Algorithms (30 s)**
"Naive Bayes multiplies word probabilities using Bayes' theorem. It's extremely fast but assumes words are independent. Logistic Regression gives each word a weight and turns the total into a probability with the sigmoid function. The Linear SVM finds the boundary with the widest margin between spam and ham, which suits thousands of sparse word features. All three get the same split, and each one's main setting was chosen by 5-fold cross-validation on the training data."

**Slide 6 – Results (55 s)**
"All three models score above 98 percent accuracy on 1,035 unseen messages. Logistic Regression and Linear SVM made exactly the same predictions: 99.03 percent accuracy, 99.19 percent precision and 93.13 percent recall. The real difference is false alarms. Naive Bayes blocked 8 real messages; the linear models blocked only 1. All three missed the same 9 spam messages. To break the tie, we repeated the experiment on 10 random splits. Linear SVM had the highest average F1 and the most stable results, so we recommend it, although its lead over Logistic Regression is very small. The linear models win because they weigh all the words together. Naive Bayes was fooled by real messages like 'are you free now, can I call now'."

**Slide 7 – Demo (60 s)** – switch to the browser
"This is our Streamlit app." Show **Home**, then click **Model Comparison**: "the same table and confusion matrices." Go to **Spam Detection** and click the *Prize* example, then **Predict**: "All three models say spam." Click the *Friend* example, then **Predict**: "Ham." Go to **Bulk SMS Detection**, drop `samples/sample_sms_labelled.csv`, press **Predict all messages**: "25 messages classified in one go, with spam and ham counts, and the predictions agree with the true labels. We can download the results as a CSV report."
*(If the demo fails, talk over the screenshot on the slide.)*

**Slide 8 – Conclusion (25 s)**
"To conclude: all three models work well, but the linear models make far fewer false alarms, and Linear SVM was the most stable, so it's our recommendation. We also report where it fails. A genuine bank credit alert was marked as spam, because the 2011 data has no modern bank alerts. A modern parcel-scam link was missed by two models. Next, we would train on recent Indian and Hinglish messages and tune the model for even higher precision."

**Slide 9 – References (5 s)**
"Our references and the GitHub link are here. Thank you. We're happy to take questions."

---
**Likely questions:** see `docs/PROJECT_GUIDE.md` §14 (27 viva questions with answers).
