import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# ── Download NLTK resources (runs once) ────────────────────────────────────
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# ── Load saved model and vectorizer ────────────────────────────────────────
# These are saved by the notebook after training
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# ── Text preprocessing (same pipeline used during training) ────────────────
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))


def clean_text(text):
    """Lowercase → tokenize → remove stopwords & non-alpha → stem."""
    text = text.lower()
    words = word_tokenize(text)
    return " ".join(
        ps.stem(word) for word in words if word.isalpha() and word not in stop_words
    )


# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Email / SMS Spam Detector",
    page_icon="📧",
    layout="centered",
)

# ── Header ──────────────────────────────────────────────────────────────────
st.title("📧 Email / SMS Spam Detector")
st.markdown(
    """
    Paste any email or SMS message below and click **Analyse** to find out
    whether it is **Spam** or **Ham** (legitimate).
    """
)

st.divider()

# ── Model metrics sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Model Performance")
    st.markdown("**Algorithm:** Bernoulli Naive Bayes")
    col1, col2 = st.columns(2)
    col1.metric("Accuracy",  "96.52 %")
    col2.metric("Precision", "96.58 %")
    col1.metric("Recall",    "77.93 %")
    col2.metric("F1 Score",  "80.00 %")
    st.divider()
    st.caption(
        "Model trained on the UCI SMS Spam Collection dataset "
        "(5 169 messages after deduplication)."
    )

# ── Input area ───────────────────────────────────────────────────────────────
message = st.text_area(
    "✉️ Enter your message here:",
    height=180,
    placeholder="e.g.  Congratulations! You've won a £1,000 prize. Call now to claim.",
)

analyse_btn = st.button("🔍 Analyse", use_container_width=True, type="primary")

# ── Prediction ───────────────────────────────────────────────────────────────
if analyse_btn:
    if not message.strip():
        st.warning("⚠️ Please enter a message before clicking Analyse.")
    else:
        # Preprocess and vectorise
        cleaned = clean_text(message)
        features = vectorizer.transform([cleaned])

        # Predict
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]

        st.divider()

        if prediction == 1:
            # Spam
            st.error("🚨 **SPAM** detected!")
            confidence = probability[1] * 100
            st.progress(int(confidence))
            st.caption(f"Spam confidence: **{confidence:.1f} %**")
        else:
            # Ham
            st.success("✅ This message looks **legitimate (Ham)**.")
            confidence = probability[0] * 100
            st.progress(int(confidence))
            st.caption(f"Ham confidence: **{confidence:.1f} %**")

        # Show cleaned tokens for transparency
        with st.expander("🔬 Preprocessed tokens (after cleaning)"):
            st.code(cleaned if cleaned else "(empty after cleaning)")

# ── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with Streamlit · Model: BernoulliNB · Dataset: UCI SMS Spam Collection")
