import streamlit as st
from utils import CSS, load_data
import pandas as pd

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

df = load_data()

st.markdown("""
<div class="page-title">📊 Data Explorer</div>
<div class="page-subtitle">Browse, filter, and search the full UCI SMS Spam Collection dataset — 5,169 messages post-deduplication.</div>
""", unsafe_allow_html=True)

# ── Dataset overview metrics ─────────────────────────────────────────────────
total = len(df)
spam_n = (df["label"]=="spam").sum()
ham_n  = (df["label"]=="ham").sum()
avg_spam_len = df[df["label"]=="spam"]["text_len"].mean()
avg_ham_len  = df[df["label"]=="ham"]["text_len"].mean()

m1,m2,m3,m4,m5 = st.columns(5)
m1.metric("Total Rows",       f"{total:,}")
m2.metric("Spam",             f"{spam_n:,}",  f"{spam_n/total*100:.1f}% of data")
m3.metric("Ham",              f"{ham_n:,}",   f"{ham_n/total*100:.1f}% of data")
m4.metric("Avg Spam Length",  f"{avg_spam_len:.0f} chars")
m5.metric("Avg Ham Length",   f"{avg_ham_len:.0f} chars")

st.markdown("<br/>", unsafe_allow_html=True)

# ── Schema card ─────────────────────────────────────────────────────────────
st.markdown("""<div class="section-label">dataset schema</div>""", unsafe_allow_html=True)
st.markdown("<br/>", unsafe_allow_html=True)

schema_cols = st.columns(4)
schema_info = [
    ("label", "categorical", "spam / ham — the target variable"),
    ("text", "string", "Raw message content (SMS/Email)"),
    ("text_len", "integer", "Character length of the message"),
    ("word_count", "integer", "Number of whitespace-separated words"),
]
extra_info = [
    ("exclamation", "integer", "Count of ! characters in the message"),
    ("question", "integer", "Count of ? characters in the message"),
    ("digits", "integer", "Count of digit characters 0–9"),
    ("caps_ratio", "float", "Fraction of uppercase letters (0.0–1.0)"),
]
more_info = [
    ("has_url", "binary", "1 if URL pattern detected, else 0"),
    ("has_phone", "binary", "1 if 5+ consecutive digits detected"),
    ("label_num", "binary", "Numeric label: 1=spam, 0=ham"),
]

for col, (col_name, dtype, desc) in zip(schema_cols, schema_info):
    color = "#FF4B4B" if col_name == "label" else ("rgba(255,200,50,0.7)" if dtype in ("integer","float","binary") else "#60a5fa")
    with col:
        st.markdown(f"""
        <div class="stat-card">
            <div style="font-family:monospace;font-size:13px;font-weight:600;color:{color};margin-bottom:6px;">{col_name}</div>
            <div style="font-size:10px;letter-spacing:1px;color:rgba(255,255,255,0.25);text-transform:uppercase;margin-bottom:8px;">{dtype}</div>
            <div style="font-size:12px;color:rgba(255,255,255,0.45);line-height:1.6;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br/>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📋 Browse Data", "🔎 Search", "📐 Statistics"])

with tab1:
    fc1, fc2, fc3 = st.columns([2,2,3])
    with fc1:
        label_filter = st.selectbox("Filter by label", ["All", "spam", "ham"])
    with fc2:
        sort_col = st.selectbox("Sort by", ["Default", "text_len ↑", "text_len ↓", "word_count ↑", "word_count ↓"])
    with fc3:
        rows_to_show = st.slider("Rows to display", 10, 200, 50, 10)

    filtered = df.copy()
    if label_filter != "All":
        filtered = filtered[filtered["label"] == label_filter]
    if sort_col == "text_len ↑":     filtered = filtered.sort_values("text_len")
    elif sort_col == "text_len ↓":   filtered = filtered.sort_values("text_len", ascending=False)
    elif sort_col == "word_count ↑": filtered = filtered.sort_values("word_count")
    elif sort_col == "word_count ↓": filtered = filtered.sort_values("word_count", ascending=False)

    display_df = filtered[["label","text","text_len","word_count","exclamation","has_url","has_phone"]].head(rows_to_show).copy()
    display_df["text"] = display_df["text"].str[:120] + "…"

    st.markdown(f"<div style='font-size:12px;color:rgba(255,255,255,0.3);margin-bottom:8px;font-family:monospace;'>Showing {min(rows_to_show, len(filtered)):,} of {len(filtered):,} rows</div>", unsafe_allow_html=True)
    st.dataframe(
        display_df,
        use_container_width=True,
        height=480,
        column_config={
            "label":       st.column_config.TextColumn("Label", width=80),
            "text":        st.column_config.TextColumn("Message (truncated)", width=400),
            "text_len":    st.column_config.NumberColumn("Length", format="%d"),
            "word_count":  st.column_config.NumberColumn("Words",  format="%d"),
            "exclamation": st.column_config.NumberColumn("!",      format="%d"),
            "has_url":     st.column_config.CheckboxColumn("URL?"),
            "has_phone":   st.column_config.CheckboxColumn("Phone?"),
        },
        hide_index=True,
    )

with tab2:
    query = st.text_input("🔎 Search messages", placeholder="e.g. free prize, call now, congratulations…")
    if query:
        results = df[df["text"].str.contains(query, case=False, na=False)]
        st.markdown(f"<div style='font-size:13px;color:rgba(255,255,255,0.4);margin:8px 0;font-family:monospace;'>{len(results)} matches found</div>", unsafe_allow_html=True)

        spam_matches = (results["label"]=="spam").sum()
        ham_matches  = (results["label"]=="ham").sum()
        sr1, sr2 = st.columns(2)
        sr1.metric("Spam matches",    spam_matches, f"{spam_matches/len(results)*100:.1f}% of results" if results.shape[0]>0 else "")
        sr2.metric("Ham matches",     ham_matches,  f"{ham_matches/len(results)*100:.1f}% of results"  if results.shape[0]>0 else "")

        st.dataframe(
            results[["label","text","text_len","word_count"]].head(100),
            use_container_width=True,
            height=400,
            column_config={
                "label":      st.column_config.TextColumn("Label", width=80),
                "text":       st.column_config.TextColumn("Message"),
                "text_len":   st.column_config.NumberColumn("Length"),
                "word_count": st.column_config.NumberColumn("Words"),
            },
            hide_index=True,
        )
    else:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.02);border:1px dashed rgba(255,255,255,0.08);border-radius:12px;padding:48px;text-align:center;">
            <div style="font-size:32px;margin-bottom:12px;">🔎</div>
            <div style="font-size:14px;color:rgba(255,255,255,0.3);">Type a keyword to search through all 5,169 messages</div>
        </div>
        """, unsafe_allow_html=True)

with tab3:
    st.markdown("""<div class="section-label" style="margin-bottom:14px;">descriptive statistics</div>""", unsafe_allow_html=True)

    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("**Spam messages**")
        spam_stats = df[df["label"]=="spam"][["text_len","word_count","exclamation","caps_ratio"]].describe().round(2)
        st.dataframe(spam_stats, use_container_width=True)

    with sc2:
        st.markdown("**Ham messages**")
        ham_stats = df[df["label"]=="ham"][["text_len","word_count","exclamation","caps_ratio"]].describe().round(2)
        st.dataframe(ham_stats, use_container_width=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("""<div class="section-label" style="margin-bottom:14px;">feature averages by label</div>""", unsafe_allow_html=True)

    compare = df.groupby("label")[["text_len","word_count","exclamation","question","digits","caps_ratio","has_url","has_phone"]].mean().round(3).T
    compare.index.name = "Feature"
    st.dataframe(compare, use_container_width=True)
