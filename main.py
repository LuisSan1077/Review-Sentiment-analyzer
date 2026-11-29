"""Review Sentiment Analyzer

Scores every review in a CSV with VADER sentiment analysis, summarizes how
sentiment lines up with star ratings, flags reviews whose words disagree with
their stars, maps the strongest positive and negative words, and saves charts.

Usage:
    python main.py reviews.csv
    python main.py reviews.csv --text content --rating rating --id id --out output --show

For the point-and-click version, run:  streamlit run app.py
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from vaderSentiment.vaderSentiment import NEGATE, SentimentIntensityAnalyzer

SIA = SentimentIntensityAnalyzer()
NEGATIONS = {w.replace("'", "") for w in NEGATE} | set(NEGATE) | {"no", "nothing", "none", "nobody", "never"}
EMPTY = {"neg": 0.0, "neu": 0.0, "pos": 0.0, "compound": 0.0}


COLUMN_NAMES = {"text": ["content", "review", "text", "body", "review_body", "comment"],
                "rating": ["rating", "stars", "star_rating", "score"],
                "id": ["id", "review_id", "reviewid"]}


def guess_column(cols, kind: str, fallback: int = 0) -> int:
    """Index of the column that most likely holds the review text, rating or ID (case-insensitive)."""
    lower = {str(c).lower(): i for i, c in enumerate(cols)}
    return next((lower[g] for g in COLUMN_NAMES[kind] if g in lower), fallback)


def label(compound: float) -> str:
    """VADER's standard thresholds for overall sentiment."""
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def analyze(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """Add neg/neu/pos/compound scores and a sentiment label to each review."""
    texts = df[text_col].fillna("").astype(str)
    scores = pd.DataFrame([SIA.polarity_scores(t) if t.strip() else EMPTY for t in texts], index=df.index)
    out = pd.concat([df, scores], axis=1)
    out["sentiment"] = out["compound"].map(label)
    return out


def summarize(scored: pd.DataFrame, rating_col: str) -> pd.DataFrame:
    """Average sentiment and sentiment mix for each star rating."""
    by_star = scored.groupby(rating_col).agg(reviews=("compound", "size"), avg_compound=("compound", "mean"))
    mix = pd.crosstab(scored[rating_col], scored["sentiment"], normalize="index").mul(100).round(1)
    return by_star.join(mix.add_suffix(" %")).round(3)


def find_mismatches(scored: pd.DataFrame, rating_col: str) -> pd.DataFrame:
    """Reviews whose text disagrees with their stars: 4-5 stars but negative text, or 1-2 stars but positive text."""
    r = scored[rating_col]
    return scored[((r >= 4) & (scored["sentiment"] == "negative")) |
                  ((r <= 2) & (scored["sentiment"] == "positive"))]


def word_impact(texts) -> tuple[Counter, Counter]:
    """How much each sentiment word pushed the reviews positive or negative.

    Every word VADER knows has a score from about -4 to +4. A word's impact is its
    score added up over every time it appears, flipped when one of the three words
    before it is a negation ("not good" counts against "good"). Returns
    (positive_words, negative_words), each mapping word -> total impact.
    """
    totals: Counter = Counter()
    for text in texts:
        tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", str(text).lower())
        for i, tok in enumerate(tokens):
            valence = SIA.lexicon.get(tok)
            if valence is None or tok in NEGATIONS:
                continue
            if any(t in NEGATIONS for t in tokens[max(0, i - 3):i]):
                valence = -valence
            totals[tok] += valence
    pos = Counter({w: v for w, v in totals.items() if v > 0})
    neg = Counter({w: -v for w, v in totals.items() if v < 0})
    return pos, neg


def _wordcloud(ax, freqs: Counter, colors: list, title: str) -> None:
    from wordcloud import WordCloud

    ax.set_title(title, fontsize=14, fontweight="bold", color=colors[0])
    ax.axis("off")
    if not freqs:
        ax.text(0.5, 0.5, "No words found", ha="center", va="center", color="#777")
        return
    cloud = WordCloud(width=900, height=560, background_color="white", max_words=60, prefer_horizontal=0.9,
                      random_state=7, color_func=lambda word, **_: colors[sum(map(ord, word)) % len(colors)])
    ax.imshow(cloud.generate_from_frequencies(freqs), interpolation="bilinear")


def wordmap_figure(pos: Counter, neg: Counter):
    """Side-by-side word maps of the strongest positive and negative words."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6))
    _wordcloud(a, pos, ["#1B7F3B", "#2E9E4F", "#3C8D2F", "#14532D"], "Strongest positive words")
    _wordcloud(b, neg, ["#B42318", "#D92D20", "#912018", "#7A271A"], "Strongest negative words")
    fig.tight_layout()
    return fig


def rating_distribution_figure(scored: pd.DataFrame, rating_col: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    scored[rating_col].value_counts().sort_index().plot(kind="bar", ax=ax, color="#4C78A8")
    ax.set(title="Count of reviews by star rating", xlabel="Star rating", ylabel="Reviews")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    return fig


def sentiment_by_rating_figure(scored: pd.DataFrame, rating_col: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    means = scored.groupby(rating_col)["compound"].mean()
    means.plot(kind="bar", ax=ax, color=["#E45756" if v < 0 else "#54A24B" for v in means])
    ax.axhline(0, color="#555", linewidth=0.8)
    ax.set(title="Average VADER sentiment by star rating", xlabel="Star rating",
           ylabel="Average compound score (−1 to 1)", ylim=(-1, 1))
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    return fig


def save_charts(scored: pd.DataFrame, rating_col: str, text_col: str, out_dir: Path) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = {"rating_distribution.png": rating_distribution_figure(scored, rating_col),
            "sentiment_by_rating.png": sentiment_by_rating_figure(scored, rating_col),
            "word_map.png": wordmap_figure(*word_impact(scored[text_col]))}
    paths = []
    for name, fig in figs.items():
        paths.append(out_dir / name)
        fig.savefig(paths[-1], dpi=150)
    return paths


def load(df: pd.DataFrame, rating_col: str) -> tuple:
    """Make ratings numeric and drop rows without one. Returns (clean data, rows dropped)."""
    df = df.copy()
    df[rating_col] = pd.to_numeric(df[rating_col], errors="coerce")
    dropped = int(df[rating_col].isna().sum())
    return df.dropna(subset=[rating_col]), dropped


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze review sentiment and compare it to star ratings.")
    p.add_argument("csv", help="path to a CSV of reviews")
    p.add_argument("--text", default="content", help="column with the review text (default: content)")
    p.add_argument("--rating", default="rating", help="column with the star rating (default: rating)")
    p.add_argument("--id", default="id", help="column with the review ID (default: id)")
    p.add_argument("--out", default="output", help="folder for charts and the scored CSV (default: output)")
    p.add_argument("--show", action="store_true", help="also open the charts in a window")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    missing = [c for c in (args.text, args.rating, args.id) if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing column(s) {missing}. Columns found: {list(df.columns)}. "
                         "Use --text / --rating / --id to point at the right ones.")
    df, dropped = load(df, args.rating)
    if df.empty:
        raise SystemExit(f"No numeric values in the '{args.rating}' column.")

    scored = analyze(df, args.text)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_dir / "scored_reviews.csv", index=False)

    print(f"Reviews analyzed: {len(scored)}" + (f" (skipped {dropped} without a numeric rating)" if dropped else ""))
    print(f"Average compound score: {scored['compound'].mean():.3f}")
    print("Overall mix: " + ", ".join(f"{k} {v:.0f}%" for k, v in
                                       scored["sentiment"].value_counts(normalize=True).mul(100).items()))
    print("\nBy star rating:")
    print(summarize(scored, args.rating).to_string())

    pos, neg = word_impact(scored[args.text])
    print("\nStrongest positive words: " + ", ".join(w for w, _ in pos.most_common(8)))
    print("Strongest negative words: " + ", ".join(w for w, _ in neg.most_common(8)))

    mismatch = find_mismatches(scored, args.rating)
    print(f"\nReviews whose text disagrees with their stars: {len(mismatch)}")
    for _, r in mismatch.head(5).iterrows():
        print(f"  [{r[args.id]}] {r[args.rating]:g}★ {r['sentiment']}: {str(r[args.text])[:90]}")

    for path in save_charts(scored, args.rating, args.text, out_dir):
        print(f"Saved {path}")
    print(f"Saved {out_dir / 'scored_reviews.csv'}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
