import streamlit as st
import pickle
import nltk
import os
from pathlib import Path
from nltk.stem import PorterStemmer
import pandas as pd
import re
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent

# ── Fix NLTK Windows path-security bug ───────────────────────────────────────
# On Windows, nltk_data may end up in two locations (Microsoft Store Python
# vs system Python). We pin a single download dir so NLTK always finds it.
_NLTK_DIR = os.path.join(os.path.expanduser("~"), "nltk_data")
os.makedirs(_NLTK_DIR, exist_ok=True)
if _NLTK_DIR not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DIR)

nltk.download("punkt_tab", download_dir=_NLTK_DIR, quiet=True)
nltk.download("punkt",     download_dir=_NLTK_DIR, quiet=True)
nltk.download("stopwords", download_dir=_NLTK_DIR, quiet=True)

# Import AFTER download so the fixed path is in effect
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

ps = PorterStemmer()
stop_words = set(stopwords.words("english"))


def load_model():
    with open(ROOT / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(ROOT / "vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def clean_text(text):
    text = text.lower()
    words = word_tokenize(text)
    return " ".join(
        ps.stem(word) for word in words if word.isalpha() and word not in stop_words
    )


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "spam.csv", encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "text"]
    df = df.dropna(subset=["text"]).drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["text_len"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()
    df["exclamation"] = df["text"].str.count("!")
    df["question"] = df["text"].str.count(r"\?")
    df["digits"] = df["text"].str.count(r"[0-9]")
    df["caps_ratio"] = df["text"].apply(lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1))
    df["has_url"] = df["text"].str.contains(r"http|www|\.com|bit\.ly", case=False, regex=True).astype(int)
    df["has_phone"] = df["text"].str.count(r"\d").ge(5).astype(int)
    df["label_num"] = (df["label"] == "spam").astype(int)
    return df


SPAM_COLOR = "#FF4B4B"
HAM_COLOR  = "#00C49A"
BG_COLOR   = "#0F1117"
CARD_COLOR = "#1A1D27"


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0D0F18 !important;
    border-right: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stSidebar"] * { color: #c8c8d0 !important; }
[data-testid="stSidebarNavLink"] {
    border-radius: 10px !important;
    margin: 2px 8px !important;
    padding: 10px 14px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    transition: all 0.2s !important;
}
[data-testid="stSidebarNavLink"]:hover {
    background: rgba(255,255,255,0.07) !important;
}
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background: rgba(255, 75, 75, 0.15) !important;
    color: #FF4B4B !important;
    border-left: 2px solid #FF4B4B !important;
}

/* Main bg */
.stApp { background: #0F1117; }

/* Metric cards */
[data-testid="stMetric"] {
    background: #1A1D27;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 18px 20px !important;
}
[data-testid="stMetricLabel"] { font-size: 11px !important; letter-spacing: 1px; color: rgba(255,255,255,0.4) !important; text-transform: uppercase; }
[data-testid="stMetricValue"] { font-family: 'Space Grotesk', sans-serif !important; font-size: 26px !important; font-weight: 700 !important; color: #f0eee8 !important; }
[data-testid="stMetricDelta"] { font-size: 12px !important; }

/* Tabs */
[data-testid="stTabs"] button {
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    border-radius: 8px 8px 0 0 !important;
}

/* Buttons */
.stButton > button {
    background: #FF4B4B !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 12px 24px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #e03e3e !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(255,75,75,0.3) !important;
}

/* Text area / input */
.stTextArea textarea {
    background: #1A1D27 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    color: #e8e6e0 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 13px !important;
}
.stTextArea textarea:focus {
    border-color: rgba(255,75,75,0.4) !important;
    box-shadow: 0 0 0 2px rgba(255,75,75,0.1) !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: #1A1D27 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* Hide streamlit branding */
#MainMenu, footer { visibility: hidden; }

/* Divider */
hr { border-color: rgba(255,255,255,0.06) !important; }

/* Custom badges */
.badge-spam {
    background: rgba(255,75,75,0.15);
    color: #FF4B4B;
    border: 1px solid rgba(255,75,75,0.3);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    font-family: 'Space Grotesk', sans-serif;
    letter-spacing: 1px;
}
.badge-ham {
    background: rgba(0,196,154,0.12);
    color: #00C49A;
    border: 1px solid rgba(0,196,154,0.3);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    font-family: 'Space Grotesk', sans-serif;
    letter-spacing: 1px;
}
.page-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 32px;
    font-weight: 700;
    color: #f0eee8;
    letter-spacing: -0.5px;
    margin-bottom: 4px;
}
.page-subtitle {
    font-size: 14px;
    color: rgba(255,255,255,0.4);
    margin-bottom: 28px;
    line-height: 1.6;
}
.section-label {
    font-size: 10px;
    letter-spacing: 1.5px;
    color: rgba(255,255,255,0.25);
    text-transform: uppercase;
    font-weight: 500;
    margin-bottom: 10px;
}
.stat-card {
    background: #1A1D27;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 20px 22px;
}
.verdict-spam {
    background: linear-gradient(135deg, rgba(255,75,75,0.12) 0%, rgba(255,75,75,0.05) 100%);
    border: 1px solid rgba(255,75,75,0.3);
    border-radius: 16px;
    padding: 24px 28px;
}
.verdict-ham {
    background: linear-gradient(135deg, rgba(0,196,154,0.1) 0%, rgba(0,196,154,0.03) 100%);
    border: 1px solid rgba(0,196,154,0.3);
    border-radius: 16px;
    padding: 24px 28px;
}
.token-chip {
    display: inline-block;
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.08);
    color: rgba(255,255,255,0.55);
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 12px;
    font-family: monospace;
    margin: 3px;
}

/* Clickable landing-page cards */
[data-testid="stPageLink"] {
    height: 100%;
}
[data-testid="stPageLink"] > div {
    height: 100%;
}
[data-testid="stPageLink"] a[data-testid="stPageLink-NavLink"] {
    background: #1A1D27;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    min-height: 170px;
    padding: 20px 22px;
    align-items: flex-start;
    justify-content: flex-start;
    flex-direction: column;
    gap: 12px;
    transition: all 0.2s ease;
}
[data-testid="stPageLink"] a[data-testid="stPageLink-NavLink"]:hover {
    background: rgba(255,255,255,0.05);
    border-color: rgba(255,75,75,0.28);
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(0,0,0,0.18);
}
[data-testid="stPageLink"] [data-testid="stMarkdownContainer"] {
    width: 100%;
}
[data-testid="stPageLink"] [data-testid="stMarkdownContainer"] p {
    margin: 0;
    color: rgba(255,255,255,0.42);
    line-height: 1.6;
    font-size: 13px;
}
[data-testid="stPageLink"] [data-testid="stMarkdownContainer"] strong {
    display: block;
    margin-bottom: 8px;
    color: #f0eee8;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 15px;
    font-weight: 600;
}
</style>
"""
