"""
Streamlit Web Application — Article Summarization Tool (Route Final Project 3.10)
Also powers historical story & monument summarization for OmniEgypt.
"""

import json
from pathlib import Path
import streamlit as st

from model.predict import inference, load_metrics_summary

st.set_page_config(
    page_title="Article Summarization Tool (NLP)",
    page_icon="📝",
    layout="wide",
)

st.title("📝 AI Article Summarization Tool")
st.caption("Route Academy AI/ML Final Project (3.10) + OmniEgypt Historical Content Summarizer — Built by Kareem Khaled")

metrics = load_metrics_summary()
if metrics:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Method", metrics.get("selected_model", "Tuned TextRank"))
    c2.metric("ROUGE-1 F1", f"{metrics.get('best_rouge1', 0):.2%}")
    c3.metric("ROUGE-2 F1", f"{metrics.get('best_rouge2', 0):.2%}")
    c4.metric("ROUGE-L F1", f"{metrics.get('best_rougel', 0):.2%}")

st.divider()

# Load built-in sample articles (News + OmniEgypt Egyptian Monuments)
data_path = Path(__file__).resolve().parent / "data" / "articles_benchmark.json"
samples = json.loads(data_path.read_text(encoding="utf-8")) if data_path.exists() else []
sample_titles = ["-- Paste your own article --"] + [f"{s['title']} ({s['category']})" for s in samples]

col_left, col_right = st.columns([2, 1])
with col_left:
    chosen = st.selectbox("Choose a sample article or paste your own below:", sample_titles)
    default_text = ""
    if chosen != "-- Paste your own article --":
        idx = sample_titles.index(chosen) - 1
        default_text = samples[idx]["article"]

    article_text = st.text_area(
        "Article / Historical Story Text (English or Arabic)",
        value=default_text,
        height=240,
        placeholder="Paste any long news article, blog post, or Egyptian monument story here...",
    )

with col_right:
    st.markdown("**Summarization Settings**")
    mode = st.radio(
        "Engine Mode",
        ["extractive", "abstractive"],
        format_func=lambda m: (
            "Extractive TextRank (Fast, Offline, EN + AR)"
            if m == "extractive"
            else "Abstractive DistilBART (Hugging Face Transformers, falls back if offline)"
        ),
    )
    use_fixed = st.checkbox("Choose exact sentence count", value=True)
    if use_fixed:
        num_sentences = st.slider("Summary Sentences", min_value=1, max_value=6, value=2)
        ratio = 0.35
    else:
        num_sentences = None
        ratio = st.slider("Summary Ratio", min_value=0.15, max_value=0.65, value=0.35, step=0.05)

    run_btn = st.button("✨ Summarize Article", type="primary", use_container_width=True)

if run_btn:
    if not article_text.strip():
        st.warning("Please paste an article or select a sample first.")
    else:
        with st.spinner("Generating summary..."):
            res = inference(article_text, num_sentences=num_sentences, ratio=ratio, mode=mode)

        st.subheader("Generated Summary")
        st.success(res["summary"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Engine Used", res.get("mode_used", "TextRank"))
        m2.metric("Original Words", res["original_word_count"])
        m3.metric("Summary Words", res["summary_word_count"])
        m4.metric("Compression", f"{res['compression_ratio'] * 100:.1f}%")

        if res.get("selected_sentences"):
            with st.expander("🔍 Sentence Importance Scores (Explainability)"):
                for item in res["selected_sentences"]:
                    st.markdown(f"- **Sentence #{item['index'] + 1}** (`score = {item['score']:.4f}`): {item['sentence']}")
