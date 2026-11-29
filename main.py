"""Review Sentiment Analyzer

Scores every review in a CSV with VADER sentiment analysis, summarizes how
sentiment lines up with star ratings, and saves two charts.

Usage:
    python main.py reviews.csv
    python main.py reviews.csv --text content --rating rating --id id --out output --show
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def label(compound: float) -> str:
    """VADER's standard thresholds for overall sentiment."""
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def analyze(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """Add neg/neu/pos/compound scores and a sentiment label to each review."""
    sia = SentimentIntensityAnalyzer()
    texts = df[text_col].fillna("").astype(str)
    scores = pd.DataFrame([sia.polarity_scores(t) if t.strip() else
                           {"neg": 0.0, "neu": 0.0, "pos": 0.0, "compound": 0.0} for t in texts],
                          index=df.index)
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


def save_charts(scored: pd.DataFrame, rating_col: str, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(8, 4.5))
    scored[rating_col].value_counts().sort_index().plot(kind="bar", ax=ax, color="#4C78A8")
    ax.set(title="Count of reviews by star rating", xlabel="Star rating", ylabel="Reviews")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    paths.append(out_dir / "rating_distribution.png")
    fig.savefig(paths[-1], dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    means = scored.groupby(rating_col)["compound"].mean()
    means.plot(kind="bar", ax=ax, color=["#E45756" if v < 0 else "#54A24B" for v in means])
    ax.axhline(0, color="#555", linewidth=0.8)
    ax.set(title="Average VADER sentiment by star rating", xlabel="Star rating",
           ylabel="Average compound score (−1 to 1)", ylim=(-1, 1))
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    paths.append(out_dir / "sentiment_by_rating.png")
    fig.savefig(paths[-1], dpi=150)
    return paths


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

    df[args.rating] = pd.to_numeric(df[args.rating], errors="coerce")
    dropped = int(df[args.rating].isna().sum())
    df = df.dropna(subset=[args.rating])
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

    mismatch = find_mismatches(scored, args.rating)
    print(f"\nReviews whose text disagrees with their stars: {len(mismatch)}")
    for _, r in mismatch.head(5).iterrows():
        print(f"  [{r[args.id]}] {r[args.rating]:g}★ {r['sentiment']}: {str(r[args.text])[:90]}")

    for path in save_charts(scored, args.rating, out_dir):
        print(f"Saved {path}")
    print(f"Saved {out_dir / 'scored_reviews.csv'}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
