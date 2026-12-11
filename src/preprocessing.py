"""
preprocessing.py
----------------
Turns a raw SMS into clean, normalised text.

Design choice: spam often contains URLs, phone numbers, prices and
numbers ("Call 09061701461 to claim £900"). If we simply deleted all
digits and symbols (as many tutorials do) we would throw away the strongest
spam clues. Instead we REPLACE them with placeholder words:

    http://xyz.com   -> urltoken
    a@b.com          -> emailtoken
    £, $, €, ₹, rs   -> currencytoken
    09061701461      -> phonetoken      (5 or more digits in a row)
    900, 2nd         -> numtoken

The model can then learn "messages with phonetoken + currencytoken are
usually spam" without memorising every single phone number.

Leakage note: clean_text() looks at ONE message at a time and learns
nothing from the dataset, so using it on train and test data cannot leak
information. All learning (vocabulary, IDF weights) happens later inside
the TF-IDF vectorizer, which is fitted on the training data only.
"""
import html
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|net|org|co\.uk|biz|info)\b\S*)")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
CURRENCY_RE = re.compile(r"[£$€₹]|\brs\.?(?=\s?\d)|\binr\b")
PHONE_RE = re.compile(r"\b\d{5,}\b")
NUMBER_RE = re.compile(r"\d+")
NON_WORD_RE = re.compile(r"[^a-z\s]")      # after the replacements, keep letters only
SPACES_RE = re.compile(r"\s+")
APOSTROPHE_RE = re.compile(r"['\u2019]")

# Stop words = very common words ("the", "is", "and") that carry little meaning.
# scikit-learn's English list also contains words that ARE useful spam signals
# ("call", "now", "free", "please" ...), so we keep those.
KEEP_WORDS = {
    "call", "now", "free", "please", "get", "back", "give", "first", "top",
    "find", "hundred", "thousand", "won", "bill", "show", "full", "fire",
}
# Because apostrophes are removed, "don't" becomes "dont"; add those short forms too.
EXTRA_STOP_WORDS = {"im", "dont", "ive", "youre", "cant", "didnt", "doesnt", "thats", "isnt", "ill", "id"}
STOP_WORDS = sorted((set(ENGLISH_STOP_WORDS) | EXTRA_STOP_WORDS) - KEEP_WORDS)


def clean_text(text):
    """Normalise one SMS message and return the cleaned string."""
    if text is None:
        return ""
    text = html.unescape(str(text)).lower()    # "&lt;" -> "<" (the dataset contains HTML codes)
    text = APOSTROPHE_RE.sub("", text)         # "you've" -> "youve", "don't" -> "dont"
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = CURRENCY_RE.sub(" currencytoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = NUMBER_RE.sub(" numtoken ", text)
    text = NON_WORD_RE.sub(" ", text)          # punctuation, emojis, symbols -> space
    text = SPACES_RE.sub(" ", text).strip()    # many spaces -> one space
    return text


def tokenize(text, remove_stop_words=True):
    """Split a message into a list of words (used for word-frequency analysis)."""
    words = clean_text(text).split()
    if remove_stop_words:
        stop = set(STOP_WORDS)
        words = [w for w in words if w not in stop and len(w) > 1]
    return words


if __name__ == "__main__":
    sample = "WINNER!! You've won £900. Call 09061701461 or visit www.claim-now.com before 5pm"
    print("Original :", sample)
    print("Cleaned  :", clean_text(sample))
    print("Tokens   :", tokenize(sample))
