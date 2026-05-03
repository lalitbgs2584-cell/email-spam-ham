import streamlit as st
from utils import CSS, load_data, SPAM_COLOR, HAM_COLOR
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import re
from collections import Counter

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
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", linecolor="rgba(255,255,255,0.08)", tickfont=dict(size=11)),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", linecolor="rgba(255,255,255,0.08)", tickfont=dict(size=11)),
)

df = load_data()

st.markdown("""
<div class="page-title">📈 Exploratory Data Analysis</div>
<div class="page-subtitle">Visual breakdown of the dataset — distributions, feature correlations, word frequencies, and signal analysis.</div>
""", unsafe_allow_html=True)

# ── Chart 1+2: Class distribution + Pie ──────────────────────────────────────
row1_l, row1_r = st.columns([3,2], gap="large")

with row1_l:
    st.markdown("""<div class="section-label">class distribution</div>""", unsafe_allow_html=True)
    label_counts = df["label"].value_counts()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["Ham (Legitimate)", "Spam"],
        y=[label_counts["ham"], label_counts["spam"]],
        marker_color=[HAM_COLOR, SPAM_COLOR],
        marker_line_width=0,
        text=[f"{label_counts['ham']:,}", f"{label_counts['spam']:,}"],
        textposition="outside",
        textfont=dict(size=13, color="rgba(255,255,255,0.7)"),
    ))
    fig.update_layout(**PLOT_LAYOUT, height=280, showlegend=False,
                      yaxis_title="Message Count", bargap=0.4)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with row1_r:
    st.markdown("""<div class="section-label">label split</div>""", unsafe_allow_html=True)
    fig2 = go.Figure(data=[go.Pie(
        labels=["Ham", "Spam"],
        values=[label_counts["ham"], label_counts["spam"]],
        hole=0.6,
        marker_colors=[HAM_COLOR, SPAM_COLOR],
        textinfo="percent+label",
        textfont=dict(size=13),
        hoverinfo="label+value+percent",
    )])
    fig2.update_layout(**{k:v for k,v in PLOT_LAYOUT.items() if k not in ("xaxis","yaxis")},
                       height=280, showlegend=False,
                       annotations=[dict(text="5,169<br>messages", x=0.5, y=0.5,
                                         font_size=14, showarrow=False,
                                         font_color="rgba(255,255,255,0.6)")])
    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

st.markdown("<br/>", unsafe_allow_html=True)

# ── Chart 3: Message length distribution ─────────────────────────────────────
st.markdown("""<div class="section-label">message length distribution (characters)</div>""", unsafe_allow_html=True)

fig3 = go.Figure()
for label, color, name in [("spam", SPAM_COLOR, "Spam"), ("ham", HAM_COLOR, "Ham")]:
    subset = df[df["label"]==label]["text_len"]
    fig3.add_trace(go.Histogram(
        x=subset, name=name, marker_color=color,
        opacity=0.75, nbinsx=60, marker_line_width=0,
    ))
fig3.update_layout(**PLOT_LAYOUT, height=300, barmode="overlay",
                   xaxis_title="Character Length", yaxis_title="Count",
                   xaxis_range=[0, 250])
st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

st.markdown("<br/>", unsafe_allow_html=True)

# ── Charts 4+5: Word count + Exclamations ────────────────────────────────────
r3l, r3r = st.columns(2, gap="large")

with r3l:
    st.markdown("""<div class="section-label">word count distribution</div>""", unsafe_allow_html=True)
    fig4 = go.Figure()
    for label, color, name in [("spam", SPAM_COLOR, "Spam"), ("ham", HAM_COLOR, "Ham")]:
        subset = df[df["label"]==label]["word_count"]
        fig4.add_trace(go.Box(
            y=subset, name=name, marker_color=color,
            line_color=color, boxmean=True,
            fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.15)",
        ))
    fig4.update_layout(**PLOT_LAYOUT, height=320, yaxis_title="Word Count", showlegend=True)
    st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})

with r3r:
    st.markdown("""<div class="section-label">exclamation marks per message</div>""", unsafe_allow_html=True)
    buckets = ["0", "1", "2", "3+"]
    spam_excl = [
        (df[df["label"]=="spam"]["exclamation"]==0).sum(),
        (df[df["label"]=="spam"]["exclamation"]==1).sum(),
        (df[df["label"]=="spam"]["exclamation"]==2).sum(),
        (df[df["label"]=="spam"]["exclamation"]>=3).sum(),
    ]
    ham_excl = [
        (df[df["label"]=="ham"]["exclamation"]==0).sum(),
        (df[df["label"]=="ham"]["exclamation"]==1).sum(),
        (df[df["label"]=="ham"]["exclamation"]==2).sum(),
        (df[df["label"]=="ham"]["exclamation"]>=3).sum(),
    ]
    fig5 = go.Figure()
    fig5.add_trace(go.Bar(x=buckets, y=spam_excl, name="Spam", marker_color=SPAM_COLOR, marker_line_width=0))
    fig5.add_trace(go.Bar(x=buckets, y=ham_excl,  name="Ham",  marker_color=HAM_COLOR,  marker_line_width=0))
    fig5.update_layout(**PLOT_LAYOUT, height=320, barmode="group",
                       xaxis_title="! count", yaxis_title="Messages")
    st.plotly_chart(fig5, use_container_width=True, config={"displayModeBar": False})

st.markdown("<br/>", unsafe_allow_html=True)

# ── Chart 6: Feature comparison radar / bar ───────────────────────────────────
st.markdown("""<div class="section-label">feature signal comparison (spam vs ham averages)</div>""", unsafe_allow_html=True)

features_compare = {
    "Avg length / 10":     [df[df["label"]=="spam"]["text_len"].mean()/10, df[df["label"]=="ham"]["text_len"].mean()/10],
    "Avg words":           [df[df["label"]=="spam"]["word_count"].mean(), df[df["label"]=="ham"]["word_count"].mean()],
    "Avg ! marks × 5":    [df[df["label"]=="spam"]["exclamation"].mean()*5, df[df["label"]=="ham"]["exclamation"].mean()*5],
    "Digits × 0.1":       [df[df["label"]=="spam"]["digits"].mean()*0.1, df[df["label"]=="ham"]["digits"].mean()*0.1],
    "Caps ratio × 100":   [df[df["label"]=="spam"]["caps_ratio"].mean()*100, df[df["label"]=="ham"]["caps_ratio"].mean()*100],
    "URL presence × 20":  [df[df["label"]=="spam"]["has_url"].mean()*20, df[df["label"]=="ham"]["has_url"].mean()*20],
    "Phone × 20":         [df[df["label"]=="spam"]["has_phone"].mean()*20, df[df["label"]=="ham"]["has_phone"].mean()*20],
}

fig6 = go.Figure()
feats = list(features_compare.keys())
spam_vals = [v[0] for v in features_compare.values()]
ham_vals  = [v[1] for v in features_compare.values()]
fig6.add_trace(go.Bar(x=feats, y=spam_vals, name="Spam", marker_color=SPAM_COLOR, marker_line_width=0))
fig6.add_trace(go.Bar(x=feats, y=ham_vals,  name="Ham",  marker_color=HAM_COLOR,  marker_line_width=0))
fig6.update_layout(**PLOT_LAYOUT, height=320, barmode="group",
                   yaxis_title="Scaled value", xaxis_tickangle=-15)
st.plotly_chart(fig6, use_container_width=True, config={"displayModeBar": False})

st.markdown("<br/>", unsafe_allow_html=True)

# ── Charts 7+8: Top words spam vs ham ─────────────────────────────────────────
r4l, r4r = st.columns(2, gap="large")

stop_set = {"the","a","an","is","it","in","on","and","or","to","of","for","this","that","was","are","be",
            "with","you","your","have","has","will","we","i","our","at","by","from","not","as","but","if",
            "they","their","can","do","did","he","she","me","my","so","up","out","about","what","which",
            "all","also","just","how","when","where","who","more","no","yes","been","its","were","us",
            "them","had","would","could","should","am","pm","get","got","now","one","day","new","dont","im",
            "its","ill","ive","dont","cant","wont","thats"}

def top_words(texts, n=12):
    words = re.findall(r"\b[a-z]{3,}\b", " ".join(texts).lower())
    return Counter(w for w in words if w not in stop_set).most_common(n)

with r4l:
    st.markdown("""<div class="section-label">top words in spam messages</div>""", unsafe_allow_html=True)
    spam_words = top_words(df[df["label"]=="spam"]["text"].tolist())
    words_s, counts_s = zip(*spam_words)
    fig7 = go.Figure(go.Bar(
        y=list(words_s)[::-1], x=list(counts_s)[::-1],
        orientation="h", marker_color=SPAM_COLOR, marker_line_width=0,
        text=list(counts_s)[::-1], textposition="outside",
        textfont=dict(size=11, color="rgba(255,255,255,0.5)"),
    ))
    fig7.update_layout(
        **{
            **PLOT_LAYOUT,
            "height": 360,
            "showlegend": False,
            "xaxis_title": "Frequency",
            "margin": dict(l=8, r=48, t=16, b=16),
        }
    )
    st.plotly_chart(fig7, use_container_width=True, config={"displayModeBar": False})

with r4r:
    st.markdown("""<div class="section-label">top words in ham messages</div>""", unsafe_allow_html=True)
    ham_words = top_words(df[df["label"]=="ham"]["text"].tolist())
    words_h, counts_h = zip(*ham_words)
    fig8 = go.Figure(go.Bar(
        y=list(words_h)[::-1], x=list(counts_h)[::-1],
        orientation="h", marker_color=HAM_COLOR, marker_line_width=0,
        text=list(counts_h)[::-1], textposition="outside",
        textfont=dict(size=11, color="rgba(255,255,255,0.5)"),
    ))
    fig8.update_layout(
        **{
            **PLOT_LAYOUT,
            "height": 360,
            "showlegend": False,
            "xaxis_title": "Frequency",
            "margin": dict(l=8, r=48, t=16, b=16),
        }
    )
    st.plotly_chart(fig8, use_container_width=True, config={"displayModeBar": False})

st.markdown("<br/>", unsafe_allow_html=True)

# ── Chart 9: Caps ratio scatter ───────────────────────────────────────────────
st.markdown("""<div class="section-label">caps ratio vs message length (spam vs ham)</div>""", unsafe_allow_html=True)

sample_df = df.sample(min(800, len(df)), random_state=42)
fig9 = go.Figure()
for label, color, name in [("spam", SPAM_COLOR, "Spam"), ("ham", HAM_COLOR, "Ham")]:
    sub = sample_df[sample_df["label"]==label]
    fig9.add_trace(go.Scatter(
        x=sub["text_len"], y=sub["caps_ratio"],
        mode="markers", name=name,
        marker=dict(color=color, size=5, opacity=0.5, line_width=0),
    ))
fig9.update_layout(**PLOT_LAYOUT, height=300,
                   xaxis_title="Message Length (chars)", yaxis_title="Caps Ratio",
                   xaxis_range=[0,250], yaxis_range=[0,0.6])
st.plotly_chart(fig9, use_container_width=True, config={"displayModeBar": False})

st.markdown("<br/>", unsafe_allow_html=True)

# ── Chart 10: URL / Phone presence ───────────────────────────────────────────
r5l, r5r = st.columns(2, gap="large")

with r5l:
    st.markdown("""<div class="section-label">url presence</div>""", unsafe_allow_html=True)
    url_data = df.groupby("label")["has_url"].mean() * 100
    fig10 = go.Figure(go.Bar(
        x=["Ham", "Spam"],
        y=[url_data.get("ham",0), url_data.get("spam",0)],
        marker_color=[HAM_COLOR, SPAM_COLOR], marker_line_width=0,
        text=[f"{url_data.get('ham',0):.1f}%", f"{url_data.get('spam',0):.1f}%"],
        textposition="outside",
    ))
    fig10.update_layout(**PLOT_LAYOUT, height=250, yaxis_title="% with URL", showlegend=False)
    st.plotly_chart(fig10, use_container_width=True, config={"displayModeBar": False})

with r5r:
    st.markdown("""<div class="section-label">phone number presence</div>""", unsafe_allow_html=True)
    phone_data = df.groupby("label")["has_phone"].mean() * 100
    fig11 = go.Figure(go.Bar(
        x=["Ham", "Spam"],
        y=[phone_data.get("ham",0), phone_data.get("spam",0)],
        marker_color=[HAM_COLOR, SPAM_COLOR], marker_line_width=0,
        text=[f"{phone_data.get('ham',0):.1f}%", f"{phone_data.get('spam',0):.1f}%"],
        textposition="outside",
    ))
    fig11.update_layout(**PLOT_LAYOUT, height=250, yaxis_title="% with phone digits", showlegend=False)
    st.plotly_chart(fig11, use_container_width=True, config={"displayModeBar": False})
