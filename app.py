import streamlit as st

from utils import CSS, load_data


st.set_page_config(
    page_title="SpamShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_home() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 16px 8px 24px; border-bottom: 1px solid rgba(255,255,255,0.07); margin-bottom: 12px;">
                <div style="display:flex;align-items:center;gap:10px;">
                    <div style="width:36px;height:36px;background:#FF4B4B;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:18px;">🛡️</div>
                    <div>
                        <div style="font-family:'Space Grotesk',sans-serif;font-size:16px;font-weight:700;color:#f0eee8;">SpamShield</div>
                        <div style="font-size:11px;color:rgba(255,255,255,0.3);font-family:monospace;">BernoulliNB · v1.0</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="section-label">navigation</div>
            <div style="font-size:12px;color:rgba(255,255,255,0.38);line-height:1.8;">
                Use the top navigation bar or jump straight into any section from the cards on this page.
            </div>
            """,
            unsafe_allow_html=True,
        )

    df = load_data()
    spam_count = (df["label"] == "spam").sum()
    ham_count = (df["label"] == "ham").sum()
    total = len(df)

    st.markdown(
        """
        <div style="padding: 48px 0 32px;">
            <div style="display:inline-block;background:rgba(255,75,75,0.1);border:1px solid rgba(255,75,75,0.25);border-radius:20px;padding:5px 14px;font-size:12px;font-family:'Space Grotesk',sans-serif;color:#FF4B4B;letter-spacing:1px;font-weight:600;margin-bottom:20px;">
                ML-POWERED SPAM DETECTION
            </div>
            <h1 style="font-family:'Space Grotesk',sans-serif;font-size:52px;font-weight:700;color:#f0eee8;letter-spacing:-1.5px;line-height:1.1;margin:0 0 16px;">
                Stop Spam.<br/>
                <span style="color:#FF4B4B;">Instantly.</span>
            </h1>
            <p style="font-size:17px;color:rgba(255,255,255,0.45);max-width:560px;line-height:1.7;margin:0 0 36px;">
                An end-to-end Naive Bayes classifier trained on the UCI SMS Spam Collection.
                96.5% accuracy · Real-time predictions · Full dataset insights.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Total Messages", f"{total:,}")
    with c2:
        st.metric("Spam", f"{spam_count:,}", f"{spam_count / total * 100:.1f}%")
    with c3:
        st.metric("Ham (Legit)", f"{ham_count:,}", f"{ham_count / total * 100:.1f}%")
    with c4:
        st.metric("Accuracy", "96.52%", "+3.2% vs baseline")
    with c5:
        st.metric("Precision", "96.58%", "High confidence")

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="margin-bottom:12px;">
            <span class="section-label">what's inside</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4 = st.columns(4)
    cards = [
        (
            "detector.py",
            "🔍",
            "**Detector**  \nPaste any message and get real-time spam or ham verdicts with confidence.",
        ),
        (
            "data_explorer.py",
            "📊",
            "**Data Explorer**  \nBrowse, filter, and search the full dataset to inspect examples and patterns.",
        ),
        (
            "eda_charts.py",
            "📈",
            "**EDA & Charts**  \nExplore class balance, message lengths, word frequencies, and behavioral signals.",
        ),
        (
            "model_insight.py",
            "🤖",
            "**Model Insights**  \nReview confusion matrix, ROC curves, precision-recall tradeoffs, and token signals.",
        ),
    ]

    for col, (page_path, icon, label) in zip([f1, f2, f3, f4], cards):
        with col:
            st.page_link(page_path, label=label, icon=icon, use_container_width=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("""<span class="section-label">how it works</span>""", unsafe_allow_html=True)

    steps = [
        ("01", "Raw Text Input", "User pastes email or SMS"),
        ("02", "Lowercase", "Normalize all characters"),
        ("03", "Tokenize", "Split into individual words"),
        ("04", "Remove Stopwords", "Drop 'the', 'a', 'is'..."),
        ("05", "Porter Stemming", "'calling' -> 'call'"),
        ("06", "Count Vectorize", "Bag-of-words (5,849 features)"),
        ("07", "BernoulliNB", "Predict spam probability"),
        ("08", "Result", "Spam / Ham + confidence"),
    ]

    cols = st.columns(len(steps))
    for col, (num, title, desc) in zip(cols, steps):
        with col:
            is_last = num == "08"
            bg = "rgba(255,75,75,0.12)" if is_last else "rgba(255,255,255,0.03)"
            border = "rgba(255,75,75,0.3)" if is_last else "rgba(255,255,255,0.07)"
            color = "#FF4B4B" if is_last else "rgba(255,255,255,0.25)"
            st.markdown(
                f"""
                <div style="background:{bg};border:1px solid {border};border-radius:12px;padding:14px 12px;text-align:center;">
                    <div style="font-size:10px;font-family:monospace;color:{color};letter-spacing:1px;margin-bottom:8px;">{num}</div>
                    <div style="font-size:12px;font-weight:600;color:#e0ddd8;margin-bottom:5px;font-family:'Space Grotesk',sans-serif;">{title}</div>
                    <div style="font-size:10px;color:rgba(255,255,255,0.3);line-height:1.5;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br/><br/>", unsafe_allow_html=True)
    st.markdown("""<span class="section-label">sample messages from the dataset</span>""", unsafe_allow_html=True)
    st.markdown("<br/>", unsafe_allow_html=True)

    sc1, sc2 = st.columns(2)
    spam_samples = df[df["label"] == "spam"]["text"].sample(3, random_state=42).tolist()
    ham_samples = df[df["label"] == "ham"]["text"].sample(3, random_state=7).tolist()

    with sc1:
        st.markdown(
            """<div style="font-size:13px;font-weight:600;color:#FF4B4B;margin-bottom:10px;display:flex;align-items:center;gap:8px;">
                <span>🚨</span> Spam examples
            </div>""",
            unsafe_allow_html=True,
        )
        for msg in spam_samples:
            preview = f"{msg[:180]}{'…' if len(msg) > 180 else ''}"
            st.markdown(
                f"""
                <div style="background:rgba(255,75,75,0.06);border:1px solid rgba(255,75,75,0.15);border-radius:10px;padding:12px 16px;margin-bottom:8px;font-size:13px;color:rgba(255,255,255,0.6);line-height:1.6;">
                    {preview}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with sc2:
        st.markdown(
            """<div style="font-size:13px;font-weight:600;color:#00C49A;margin-bottom:10px;display:flex;align-items:center;gap:8px;">
                <span>✅</span> Ham (legit) examples
            </div>""",
            unsafe_allow_html=True,
        )
        for msg in ham_samples:
            preview = f"{msg[:180]}{'…' if len(msg) > 180 else ''}"
            st.markdown(
                f"""
                <div style="background:rgba(0,196,154,0.05);border:1px solid rgba(0,196,154,0.15);border-radius:10px;padding:12px 16px;margin-bottom:8px;font-size:13px;color:rgba(255,255,255,0.6);line-height:1.6;">
                    {preview}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <br/>
        <div style="text-align:center;padding:20px;border-top:1px solid rgba(255,255,255,0.05);font-size:12px;color:rgba(255,255,255,0.2);font-family:monospace;">
            SpamShield · BernoulliNB · UCI SMS Spam Collection · Built with Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )


page = st.navigation(
    [
        st.Page(render_home, title="Home", icon="🏠", default=True),
        st.Page("detector.py", title="Detector", icon="🔍"),
        st.Page("data_explorer.py", title="Data Explorer", icon="📊"),
        st.Page("eda_charts.py", title="EDA & Charts", icon="📈"),
        st.Page("model_insight.py", title="Model Insights", icon="🤖"),
    ],
    position="top",
)

page.run()
