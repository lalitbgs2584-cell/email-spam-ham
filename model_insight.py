import streamlit as st
from utils import CSS, load_data, load_model, clean_text, SPAM_COLOR, HAM_COLOR
import plotly.graph_objects as go
import plotly.figure_factory as ff
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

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

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="rgba(255,255,255,0.6)", size=12),
    margin=dict(l=16, r=16, t=36, b=16),
    legend=dict(bgcolor="rgba(255,255,255,0.04)", bordercolor="rgba(255,255,255,0.08)", borderwidth=1),
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", linecolor="rgba(255,255,255,0.08)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", linecolor="rgba(255,255,255,0.08)"),
)

@st.cache_data
def compute_metrics():
    df = load_data()
    model, vectorizer = load_model()
    df["cleaned"] = df["text"].apply(clean_text)
    X = vectorizer.transform(df["cleaned"])
    y = df["label_num"].values
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    # Top spam features
    feat_names = vectorizer.get_feature_names_out()
    log_probs = model.feature_log_prob_
    spam_idx = 1
    diff = log_probs[spam_idx] - log_probs[0]
    top_spam_idx = np.argsort(diff)[-20:][::-1]
    top_spam_feats = [(feat_names[i], float(np.exp(log_probs[spam_idx][i]))) for i in top_spam_idx]
    top_ham_idx  = np.argsort(diff)[:20]
    top_ham_feats  = [(feat_names[i], float(np.exp(log_probs[0][i]))) for i in top_ham_idx]
    return cm, fpr, tpr, roc_auc, prec, rec, top_spam_feats, top_ham_feats

st.markdown("""
<div class="page-title">🤖 Model Insights</div>
<div class="page-subtitle">Confusion matrix, ROC curve, precision-recall analysis, and the most discriminative features learned by Bernoulli Naive Bayes.</div>
""", unsafe_allow_html=True)

with st.spinner("Computing model metrics on test set…"):
    cm, fpr, tpr, roc_auc, prec, rec, top_spam_feats, top_ham_feats = compute_metrics()

# ── Top metrics ───────────────────────────────────────────────────────────────
tn, fp, fn, tp = cm.ravel()
accuracy  = (tp+tn)/(tp+tn+fp+fn)
precision = tp/(tp+fp)
recall    = tp/(tp+fn)
f1        = 2*precision*recall/(precision+recall)
specificity = tn/(tn+fp)

m1,m2,m3,m4,m5,m6 = st.columns(6)
m1.metric("Accuracy",    f"{accuracy*100:.2f}%")
m2.metric("Precision",   f"{precision*100:.2f}%")
m3.metric("Recall",      f"{recall*100:.2f}%")
m4.metric("F1 Score",    f"{f1*100:.2f}%")
m5.metric("Specificity", f"{specificity*100:.2f}%")
m6.metric("ROC AUC",     f"{roc_auc:.4f}")

st.markdown("<br/>", unsafe_allow_html=True)

# ── Confusion Matrix + ROC ────────────────────────────────────────────────────
row1l, row1r = st.columns([1,1], gap="large")

with row1l:
    st.markdown("""<div class="section-label">confusion matrix (test set)</div>""", unsafe_allow_html=True)
    z      = [[tn, fp], [fn, tp]]
    labels = [["True Neg\n(Ham→Ham)", "False Pos\n(Ham→Spam)"],
              ["False Neg\n(Spam→Ham)", "True Pos\n(Spam→Spam)"]]

    fig_cm = go.Figure(go.Heatmap(
        z=z,
        x=["Predicted Ham", "Predicted Spam"],
        y=["Actual Ham", "Actual Spam"],
        colorscale=[[0,"#1A1D27"],[0.5,"#993333"],[1,SPAM_COLOR]],
        showscale=False,
        text=[[f"<b>{tn}</b><br>True Neg", f"<b>{fp}</b><br>False Pos"],
              [f"<b>{fn}</b><br>False Neg", f"<b>{tp}</b><br>True Pos"]],
        texttemplate="%{text}",
        hoverinfo="none",
    ))
    fig_cm.update_layout(
        **{
            **{k: v for k, v in PLOT_LAYOUT.items() if k not in ("xaxis", "yaxis")},
            "height": 320,
            "xaxis": dict(side="bottom", gridcolor="rgba(0,0,0,0)"),
            "yaxis": dict(gridcolor="rgba(0,0,0,0)"),
            "font": dict(
                family="DM Sans, sans-serif",
                color="rgba(255,255,255,0.7)",
                size=13,
            ),
        }
    )
    st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

    st.markdown(f"""
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px;">
        <div style="background:rgba(0,196,154,0.1);border:1px solid rgba(0,196,154,0.2);border-radius:8px;padding:8px 14px;font-size:12px;color:#00C49A;">✓ TN: {tn} correctly identified ham</div>
        <div style="background:rgba(255,75,75,0.1);border:1px solid rgba(255,75,75,0.2);border-radius:8px;padding:8px 14px;font-size:12px;color:#FF4B4B;">✓ TP: {tp} correctly caught spam</div>
        <div style="background:rgba(255,200,50,0.08);border:1px solid rgba(255,200,50,0.2);border-radius:8px;padding:8px 14px;font-size:12px;color:rgba(255,200,50,0.8);">⚠ FP: {fp} ham flagged as spam</div>
        <div style="background:rgba(255,200,50,0.08);border:1px solid rgba(255,200,50,0.2);border-radius:8px;padding:8px 14px;font-size:12px;color:rgba(255,200,50,0.8);">⚠ FN: {fn} spam missed</div>
    </div>
    """, unsafe_allow_html=True)

with row1r:
    st.markdown("""<div class="section-label">ROC curve</div>""", unsafe_allow_html=True)
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines", name=f"BernoulliNB (AUC={roc_auc:.3f})",
        line=dict(color=SPAM_COLOR, width=2.5),
        fill="tozeroy", fillcolor="rgba(255,75,75,0.08)",
    ))
    fig_roc.add_trace(go.Scatter(
        x=[0,1], y=[0,1], mode="lines", name="Random",
        line=dict(color="rgba(255,255,255,0.2)", width=1, dash="dash"),
    ))
    fig_roc.update_layout(**PLOT_LAYOUT, height=320,
                          xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate",
                          xaxis_range=[0,1], yaxis_range=[0,1.02])
    st.plotly_chart(fig_roc, use_container_width=True, config={"displayModeBar": False})

st.markdown("<br/>", unsafe_allow_html=True)

# ── Precision-Recall ──────────────────────────────────────────────────────────
st.markdown("""<div class="section-label">precision-recall curve</div>""", unsafe_allow_html=True)
pr_auc = auc(rec, prec)
fig_pr = go.Figure()
fig_pr.add_trace(go.Scatter(
    x=rec, y=prec, mode="lines", name=f"PR Curve (AUC={pr_auc:.3f})",
    line=dict(color=HAM_COLOR, width=2.5),
    fill="tozeroy", fillcolor="rgba(0,196,154,0.07)",
))
fig_pr.update_layout(**PLOT_LAYOUT, height=280,
                     xaxis_title="Recall", yaxis_title="Precision",
                     xaxis_range=[0,1], yaxis_range=[0,1.05])
st.plotly_chart(fig_pr, use_container_width=True, config={"displayModeBar": False})

st.markdown("<br/>", unsafe_allow_html=True)

# ── Feature importance ────────────────────────────────────────────────────────
r2l, r2r = st.columns(2, gap="large")

with r2l:
    st.markdown("""<div class="section-label">top 15 spam-predicting tokens</div>""", unsafe_allow_html=True)
    spam_feats_15 = top_spam_feats[:15]
    words_s, probs_s = zip(*spam_feats_15)
    fig_sf = go.Figure(go.Bar(
        y=list(words_s)[::-1], x=list(probs_s)[::-1],
        orientation="h", marker_color=SPAM_COLOR, marker_line_width=0,
        text=[f"{p:.3f}" for p in list(probs_s)[::-1]],
        textposition="outside",
        textfont=dict(size=10, color="rgba(255,255,255,0.45)"),
    ))
    fig_sf.update_layout(
        **{
            **PLOT_LAYOUT,
            "height": 380,
            "showlegend": False,
            "xaxis_title": "P(token | Spam)",
            "margin": dict(l=8, r=60, t=16, b=16),
        }
    )
    st.plotly_chart(fig_sf, use_container_width=True, config={"displayModeBar": False})

with r2r:
    st.markdown("""<div class="section-label">top 15 ham-predicting tokens</div>""", unsafe_allow_html=True)
    ham_feats_15 = top_ham_feats[:15]
    words_h, probs_h = zip(*ham_feats_15)
    fig_hf = go.Figure(go.Bar(
        y=list(words_h)[::-1], x=list(probs_h)[::-1],
        orientation="h", marker_color=HAM_COLOR, marker_line_width=0,
        text=[f"{p:.3f}" for p in list(probs_h)[::-1]],
        textposition="outside",
        textfont=dict(size=10, color="rgba(255,255,255,0.45)"),
    ))
    fig_hf.update_layout(
        **{
            **PLOT_LAYOUT,
            "height": 380,
            "showlegend": False,
            "xaxis_title": "P(token | Ham)",
            "margin": dict(l=8, r=60, t=16, b=16),
        }
    )
    st.plotly_chart(fig_hf, use_container_width=True, config={"displayModeBar": False})

st.markdown("<br/>", unsafe_allow_html=True)

# ── How Naive Bayes works ─────────────────────────────────────────────────────
st.markdown("""<div class="section-label">how bernoulli naive bayes works</div>""", unsafe_allow_html=True)
st.markdown("<br/>", unsafe_allow_html=True)

steps = [
    ("1", "Prior probability", "P(Spam)=747/5169=14.4%\nP(Ham)=4825/5169=85.6%", "#FF4B4B"),
    ("2", "Token presence", "For each token in vocabulary (5,849), record 1 if present in message, else 0", "rgba(255,200,50,0.8)"),
    ("3", "Likelihood", "P(token|Spam) = fraction of spam messages containing that token", "#60a5fa"),
    ("4", "Bayes theorem", "P(Spam|msg) ∝ P(Spam) × ∏ P(tᵢ|Spam)", HAM_COLOR),
    ("5", "Decision", "Predict Spam if P(Spam|msg) > P(Ham|msg)", "rgba(255,255,255,0.6)"),
]

nb_cols = st.columns(5)
for col, (num, title, desc, color) in zip(nb_cols, steps):
    with col:
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);border-radius:12px;padding:16px 14px;">
            <div style="font-size:20px;font-weight:700;color:{color};font-family:'Space Grotesk',sans-serif;margin-bottom:8px;">{num}</div>
            <div style="font-size:12px;font-weight:600;color:#e0ddd8;margin-bottom:8px;">{title}</div>
            <div style="font-size:11px;color:rgba(255,255,255,0.35);line-height:1.6;white-space:pre-wrap;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br/>", unsafe_allow_html=True)

# ── Model card ─────────────────────────────────────────────────────────────────
st.markdown("""<div class="section-label">model card</div>""", unsafe_allow_html=True)
st.markdown("<br/>", unsafe_allow_html=True)
mc1, mc2, mc3 = st.columns(3)
with mc1:
    st.markdown("""
    <div class="stat-card">
        <div style="font-size:13px;font-weight:600;color:#f0eee8;margin-bottom:12px;">Algorithm</div>
        <div style="font-size:12px;color:rgba(255,255,255,0.4);line-height:1.8;">
            Model: BernoulliNB<br/>
            Vectorizer: CountVectorizer<br/>
            Features: 5,849 tokens<br/>
            Train/Test split: 80/20<br/>
            Stratified: Yes
        </div>
    </div>
    """, unsafe_allow_html=True)
with mc2:
    st.markdown("""
    <div class="stat-card">
        <div style="font-size:13px;font-weight:600;color:#f0eee8;margin-bottom:12px;">Preprocessing</div>
        <div style="font-size:12px;color:rgba(255,255,255,0.4);line-height:1.8;">
            Lowercase normalization<br/>
            NLTK word_tokenize<br/>
            English stopword removal<br/>
            Porter stemming<br/>
            Deduplication applied
        </div>
    </div>
    """, unsafe_allow_html=True)
with mc3:
    st.markdown("""
    <div class="stat-card">
        <div style="font-size:13px;font-weight:600;color:#f0eee8;margin-bottom:12px;">Dataset</div>
        <div style="font-size:12px;color:rgba(255,255,255,0.4);line-height:1.8;">
            Source: UCI SMS Spam Collection<br/>
            Original size: 5,572<br/>
            After dedup: 5,169<br/>
            Spam: 747 (14.4%)<br/>
            Ham: 4,825 (85.6%)
        </div>
    </div>
    """, unsafe_allow_html=True)
