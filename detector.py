import streamlit as st
from utils import CSS, load_model, clean_text
import time

st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div style="padding:16px 8px 24px;border-bottom:1px solid rgba(255,255,255,0.07);margin-bottom:12px;">
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:36px;height:36px;background:#FF4B4B;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:18px;">🛡️</div>
            <div>
                <div style="font-family:'Space Grotesk',sans-serif;font-size:16px;font-weight:700;color:#f0eee8;">SpamShield</div>
                <div style="font-size:11px;color:rgba(255,255,255,0.3);font-family:monospace;">BernoulliNB · v1.0</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""<div style="font-size:11px;color:rgba(255,255,255,0.25);letter-spacing:1px;text-transform:uppercase;margin-bottom:12px;">Quick load</div>""", unsafe_allow_html=True)
    if st.button("🚨 Load Spam Sample", use_container_width=True):
        st.session_state["prefill"] = "URGENT! You have WON a FREE iPhone! Click here NOW to claim your £1000 prize: bit.ly/free-prize. Reply CLAIM before midnight or forfeit your reward. T&C apply."
    if st.button("✅ Load Ham Sample", use_container_width=True):
        st.session_state["prefill"] = "Hey, are you free this Saturday? Thinking we could catch a movie or just hang out. Let me know what works for you!"
    st.markdown("""<hr style="border-color:rgba(255,255,255,0.06);margin:16px 0;"/>""", unsafe_allow_html=True)
    st.markdown("""
    <div class="section-label">model info</div>
    <div style="font-size:12px;color:rgba(255,255,255,0.4);line-height:1.8;">
        Algorithm: BernoulliNB<br/>
        Features: 5,849 tokens<br/>
        Accuracy: 96.52%<br/>
        Precision: 96.58%<br/>
        Recall: 77.93%<br/>
        F1: 80.00%
    </div>
    """, unsafe_allow_html=True)

model, vectorizer = load_model()

st.markdown("""
<div class="page-title">🔍 Spam Detector</div>
<div class="page-subtitle">Paste any email or SMS — get a real-time verdict with confidence score and token breakdown.</div>
""", unsafe_allow_html=True)

# ── History in session state ─────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state["history"] = []

prefill = st.session_state.pop("prefill", "")

left, right = st.columns([3, 2], gap="large")

with left:
    message = st.text_area(
        "✉️ Your message",
        value=prefill,
        height=220,
        placeholder="Paste your email or SMS here…\n\ne.g. URGENT: You've won £1,000! Call now to claim your prize.",
        label_visibility="visible",
    )

    char_count = len(message)
    word_count = len(message.split()) if message.strip() else 0
    mc1, mc2, mc3 = st.columns(3)
    mc1.markdown(f"<div style='font-size:12px;color:rgba(255,255,255,0.3);font-family:monospace;'>{char_count} chars</div>", unsafe_allow_html=True)
    mc2.markdown(f"<div style='font-size:12px;color:rgba(255,255,255,0.3);font-family:monospace;'>{word_count} words</div>", unsafe_allow_html=True)
    excl = message.count("!")
    mc3.markdown(f"<div style='font-size:12px;color:rgba(255,255,255,0.3);font-family:monospace;'>{excl} exclamations</div>", unsafe_allow_html=True)

    analyse_btn = st.button("🔍 Analyse Message", use_container_width=True, type="primary")

    if analyse_btn:
        if not message.strip():
            st.warning("⚠️ Please enter a message before analysing.")
        else:
            with st.spinner("Processing…"):
                time.sleep(0.4)
                cleaned = clean_text(message)
                features = vectorizer.transform([cleaned])
                prediction = model.predict(features)[0]
                proba = model.predict_proba(features)[0]

            st.markdown("<br/>", unsafe_allow_html=True)

            if prediction == 1:
                conf = proba[1] * 100
                st.markdown(f"""
                <div class="verdict-spam">
                    <div style="display:flex;align-items:center;gap:14px;margin-bottom:16px;">
                        <div style="font-size:40px;">🚨</div>
                        <div>
                            <div style="font-family:'Space Grotesk',sans-serif;font-size:28px;font-weight:700;color:#FF4B4B;letter-spacing:-0.5px;">SPAM</div>
                            <div style="font-size:13px;color:rgba(255,255,255,0.4);">High probability of unsolicited message</div>
                        </div>
                        <div style="margin-left:auto;text-align:right;">
                            <div style="font-family:'Space Grotesk',sans-serif;font-size:36px;font-weight:700;color:#FF4B4B;">{conf:.1f}%</div>
                            <div style="font-size:11px;color:rgba(255,75,75,0.6);letter-spacing:1px;">CONFIDENCE</div>
                        </div>
                    </div>
                    <div style="background:rgba(255,255,255,0.06);border-radius:4px;height:6px;overflow:hidden;">
                        <div style="background:#FF4B4B;height:100%;width:{conf}%;border-radius:4px;"></div>
                    </div>
                    <div style="margin-top:12px;font-size:12px;color:rgba(255,255,255,0.3);">⚠️ Do not click any links or reply to this message.</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                conf = proba[0] * 100
                st.markdown(f"""
                <div class="verdict-ham">
                    <div style="display:flex;align-items:center;gap:14px;margin-bottom:16px;">
                        <div style="font-size:40px;">✅</div>
                        <div>
                            <div style="font-family:'Space Grotesk',sans-serif;font-size:28px;font-weight:700;color:#00C49A;letter-spacing:-0.5px;">HAM</div>
                            <div style="font-size:13px;color:rgba(255,255,255,0.4);">This message appears legitimate</div>
                        </div>
                        <div style="margin-left:auto;text-align:right;">
                            <div style="font-family:'Space Grotesk',sans-serif;font-size:36px;font-weight:700;color:#00C49A;">{conf:.1f}%</div>
                            <div style="font-size:11px;color:rgba(0,196,154,0.6);letter-spacing:1px;">CONFIDENCE</div>
                        </div>
                    </div>
                    <div style="background:rgba(255,255,255,0.06);border-radius:4px;height:6px;overflow:hidden;">
                        <div style="background:#00C49A;height:100%;width:{conf}%;border-radius:4px;"></div>
                    </div>
                    <div style="margin-top:12px;font-size:12px;color:rgba(255,255,255,0.3);">✓ No strong spam signals detected.</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br/>", unsafe_allow_html=True)

            with st.expander("🔬 Preprocessed tokens (after cleaning)", expanded=True):
                tokens = cleaned.split()
                if tokens:
                    chips = "".join([f'<span class="token-chip">{t}</span>' for t in tokens])
                    st.markdown(f"<div style='line-height:2.5;'>{chips}</div>", unsafe_allow_html=True)
                    st.markdown(f"<div style='font-size:11px;color:rgba(255,255,255,0.2);margin-top:8px;font-family:monospace;'>{len(tokens)} tokens after stopword removal & stemming</div>", unsafe_allow_html=True)
                else:
                    st.code("(empty after cleaning)")

            st.session_state["history"].insert(0, {
                "preview": message[:50] + "…" if len(message) > 50 else message,
                "label": "SPAM" if prediction == 1 else "HAM",
                "conf": f"{conf:.1f}%",
            })
            if len(st.session_state["history"]) > 10:
                st.session_state["history"] = st.session_state["history"][:10]

with right:
    st.markdown("""<div class="section-label" style="margin-bottom:14px;">recent checks</div>""", unsafe_allow_html=True)
    if st.session_state["history"]:
        for h in st.session_state["history"]:
            color = "#FF4B4B" if h["label"] == "SPAM" else "#00C49A"
            bg    = "rgba(255,75,75,0.06)" if h["label"] == "SPAM" else "rgba(0,196,154,0.05)"
            border = "rgba(255,75,75,0.15)" if h["label"] == "SPAM" else "rgba(0,196,154,0.15)"
            st.markdown(f"""
            <div style="background:{bg};border:1px solid {border};border-radius:10px;padding:10px 14px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;">
                <div style="font-size:12px;color:rgba(255,255,255,0.5);flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-right:12px;">{h["preview"]}</div>
                <div style="font-size:11px;font-weight:700;color:{color};font-family:'Space Grotesk',sans-serif;white-space:nowrap;">{h["label"]} {h["conf"]}</div>
            </div>
            """, unsafe_allow_html=True)
        if st.button("Clear history", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()
    else:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.05);border-radius:12px;padding:32px;text-align:center;">
            <div style="font-size:24px;margin-bottom:8px;">📋</div>
            <div style="font-size:13px;color:rgba(255,255,255,0.25);">No checks yet.<br/>Analyse a message to see history.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("""<div class="section-label" style="margin-bottom:14px;">spam red flags</div>""", unsafe_allow_html=True)
    flags = [
        ("🔴", "Contains 'FREE', 'WIN', 'PRIZE'"),
        ("🔴", "Excessive exclamation marks"),
        ("🔴", "Phone numbers / short codes"),
        ("🔴", "Urgency language ('ACT NOW')"),
        ("🔴", "Suspicious URLs"),
        ("🟡", "ALL CAPS words"),
        ("🟡", "High digit-to-text ratio"),
    ]
    for icon, flag in flags:
        st.markdown(f"""<div style="font-size:12px;color:rgba(255,255,255,0.4);padding:5px 0;border-bottom:1px solid rgba(255,255,255,0.04);">{icon} {flag}</div>""", unsafe_allow_html=True)
