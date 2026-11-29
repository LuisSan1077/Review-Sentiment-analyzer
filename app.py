"""Point-and-click interface for the Review Sentiment Analyzer.

Run:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from main import (
    analyze,
    find_mismatches,
    guess_column,
    load,
    rating_distribution_figure,
    sentiment_by_rating_figure,
    summarize,
    word_impact,
    wordmap_figure,
)

SAMPLE = Path(__file__).parent / "sample" / "sample_reviews.csv"

st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="⭐", layout="wide")


@st.cache_data(show_spinner="Scoring reviews…")
def run(df: pd.DataFrame, text_col: str, rating_col: str):
    clean, dropped = load(df, rating_col)
    scored = analyze(clean, text_col)
    return scored, dropped, word_impact(scored[text_col])


st.title("⭐ Review Sentiment Analyzer")
st.caption("Upload product reviews to see whether customers' words match their star ratings, which words drive "
           "sentiment up or down, and which reviews are worth reading by hand.")

with st.sidebar:
    st.header("1. Your reviews")
    upload = st.file_uploader("CSV file", type="csv",
                              help="One row per review, with the review text and a star rating.")
    use_sample = st.toggle("Use the sample reviews", value=upload is None)
    if upload is not None and not use_sample:
        raw = pd.read_csv(upload)
    elif use_sample:
        raw = pd.read_csv(SAMPLE)
    else:
        raw = None
    if raw is not None:
        st.header("2. Columns")
        cols = list(raw.columns)
        text_col = st.selectbox("Review text", cols, index=guess_column(cols, "text"))
        rating_col = st.selectbox("Star rating", cols, index=guess_column(cols, "rating", min(1, len(cols) - 1)))
        id_options = ["(none)"] + cols
        id_col = st.selectbox("Review ID (optional)", id_options, index=guess_column(cols, "id", -1) + 1)

if raw is None:
    st.info("Upload a CSV in the sidebar, or switch on **Use the sample reviews** to try it out.")
    st.stop()
if text_col == rating_col:
    st.error("Pick different columns for the review text and the star rating.")
    st.stop()

scored, dropped, (pos, neg) = run(raw, text_col, rating_col)
if scored.empty:
    st.error(f"No numeric ratings found in **{rating_col}**. Pick the column that holds the star ratings.")
    st.stop()
if dropped:
    st.warning(f"Skipped {dropped} row(s) without a numeric rating.")

mismatches = find_mismatches(scored, rating_col)
mix = scored["sentiment"].value_counts(normalize=True).mul(100)
k = st.columns(5)
k[0].metric("Reviews", f"{len(scored):,}")
k[1].metric("Average stars", f"{scored[rating_col].mean():.2f}")
k[2].metric("Average sentiment", f"{scored['compound'].mean():+.2f}", help="VADER compound score, −1 to +1")
k[3].metric("Positive / negative", f"{mix.get('positive', 0):.0f}% / {mix.get('negative', 0):.0f}%")
k[4].metric("Words vs. stars mismatches", len(mismatches))

overview, words, flagged, table = st.tabs(["Overview", "Word map", "Flagged reviews", "All reviews"])

with overview:
    a, b = st.columns(2)
    a.pyplot(sentiment_by_rating_figure(scored, rating_col))
    b.pyplot(rating_distribution_figure(scored, rating_col))
    st.subheader("By star rating")
    st.dataframe(summarize(scored, rating_col), use_container_width=True)

with words:
    st.pyplot(wordmap_figure(pos, neg))
    st.caption("Word size = how much the word pushed reviews positive or negative: VADER's score for the word, added "
               "up over every time it appears. Negations flip it, so “not good” counts as negative.")
    a, b = st.columns(2)
    a.dataframe(pd.DataFrame(pos.most_common(10), columns=["Positive word", "Impact"]).round(1),
                hide_index=True, use_container_width=True)
    b.dataframe(pd.DataFrame(neg.most_common(10), columns=["Negative word", "Impact"]).round(1),
                hide_index=True, use_container_width=True)

with flagged:
    st.write("Reviews whose words disagree with their stars: **4–5 stars with negative text**, or **1–2 stars with "
             "positive text**. These are worth reading by hand; sarcasm and mixed reviews often land here.")
    show = [c for c in [None if id_col == "(none)" else id_col, rating_col, "sentiment", "compound", text_col] if c]
    st.dataframe(mismatches[show], hide_index=True, use_container_width=True)

with table:
    f1, f2 = st.columns(2)
    sentiments = f1.multiselect("Sentiment", ["positive", "neutral", "negative"],
                                default=["positive", "neutral", "negative"])
    stars = sorted(scored[rating_col].unique())
    chosen = f2.multiselect("Stars", stars, default=stars)
    view = scored[scored["sentiment"].isin(sentiments) & scored[rating_col].isin(chosen)]
    st.dataframe(view, hide_index=True, use_container_width=True)

st.download_button("⬇️ Download scored reviews (CSV)", scored.to_csv(index=False).encode(), "scored_reviews.csv",
                   "text/csv", type="primary")
