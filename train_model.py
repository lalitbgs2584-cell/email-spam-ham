"""
train_model.py
Run this script once to train the BernoulliNB model and save
model.pkl + vectorizer.pkl in the project directory.

Usage:
    python train_model.py
"""

import pickle
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ── Download NLTK resources ─────────────────────────────────────────────────
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# ── Load & clean dataset ────────────────────────────────────────────────────
df = pd.read_csv("spam.csv", encoding="latin1")

# Drop artifact columns
df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], inplace=True, errors="ignore")

# Rename columns
df.rename(columns={"v1": "target", "v2": "sms"}, inplace=True)

# Encode labels: ham → 0, spam → 1
le = LabelEncoder()
df["target"] = le.fit_transform(df["target"])

# Remove duplicates
df = df.drop_duplicates()

# ── Text preprocessing ──────────────────────────────────────────────────────
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))


def clean_text(text):
    """Lowercase → tokenize → remove stopwords & non-alpha → stem."""
    text = text.lower()
    words = word_tokenize(text)
    return " ".join(
        ps.stem(word) for word in words if word.isalpha() and word not in stop_words
    )


print("Cleaning text (this may take a moment)...")
df["transformed_text"] = df["sms"].apply(clean_text)

# ── Vectorise ───────────────────────────────────────────────────────────────
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df["transformed_text"]).toarray()
y = df["target"].values

# ── Train / test split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Train BernoulliNB ───────────────────────────────────────────────────────
bnb = BernoulliNB()
bnb.fit(X_train, y_train)
y_pred = bnb.predict(X_test)

# ── Evaluate ────────────────────────────────────────────────────────────────
print("=" * 50)
print("BernoulliNB")
print("=" * 50)
print(f"Accuracy : {accuracy_score(y_test, y_pred)}")
print(f"Precision: {precision_score(y_test, y_pred)}")
print(f"Recall   : {recall_score(y_test, y_pred)}")
print(f"F1 Score : {f1_score(y_test, y_pred)}")

# ── Save model & vectoriser ─────────────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(bnb, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("\nmodel.pkl and vectorizer.pkl saved successfully.")
