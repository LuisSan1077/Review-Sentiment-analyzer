# Review Sentiment Analyzer

[![Tests](https://github.com/LuisSan1077/Review-Sentiment-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/LuisSan1077/Review-Sentiment-analyzer/actions/workflows/tests.yml) ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB)

**Do customers' words match their star ratings?** This script scores every review in a CSV with VADER sentiment analysis, breaks sentiment down by star rating, flags reviews whose text disagrees with their stars, and saves charts you can drop into a report.

![Average VADER sentiment by star rating](docs/sentiment_by_rating.png)

## Why

Star ratings say *how* customers feel; the text says *why*. Putting the two side by side shows whether a product's 3-star reviews lean negative (a fixable problem worth digging into) or neutral, and surfaces reviews that are miscategorized, like a 2★ review that starts with "Love the idea…".

## Quick start

```bash
pip install -r requirements.txt
python main.py sample/sample_reviews.csv
```

Output on the included sample (30 short sample reviews written for this demo):

```
Reviews analyzed: 30
Average compound score: 0.197
Overall mix: positive 57%, negative 40%, neutral 3%

By star rating:
        reviews  avg_compound  negative %  neutral %  positive %
rating
1             5        -0.560       100.0        0.0         0.0
2             4        -0.307        75.0        0.0        25.0
3             5        -0.006        60.0       20.0        20.0
4             7         0.591         0.0        0.0       100.0
5             9         0.650        11.1        0.0        88.9

Reviews whose text disagrees with their stars: 2
  [25] 5★ negative: I was wrong to worry, this thing is awesome.
  [26] 2★ positive: Love the idea, hate the execution. Constant connection drops.
```

The two mismatches also show where a word-based model struggles: "wrong" and "worry" pull a glowing review negative, and "love" lifts a complaint. That's a good reason to read flagged reviews by hand before acting on the numbers.

It also writes to `output/`:
- `scored_reviews.csv`: every review with `neg`, `neu`, `pos`, `compound` and a `sentiment` label
- `sentiment_by_rating.png` (above) and `rating_distribution.png`

![Count of reviews by star rating](docs/rating_distribution.png)

## Use your own reviews

Any CSV works as long as it has a text column, a numeric rating and an ID. Rows without a numeric rating are skipped and counted, and blank reviews score as neutral. The defaults match exports from the [Amazon Reviews Exporter](https://microsoftedge.microsoft.com/addons/detail/amazon-reviews-exporter-/dkmkebgkmcnfpjbfhhknpggphfgnijop) browser extension (`content`, `rating`, `id`). For other column names:

```bash
python main.py my_reviews.csv --text review_body --rating stars --id review_id --out results --show
```

## How it works

- **VADER** (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based model tuned for short, informal text like reviews. It returns a `compound` score from −1 (most negative) to +1 (most positive).
- Reviews are labeled with VADER's standard cutoffs: compound ≥ 0.05 is positive, ≤ −0.05 is negative, and anything in between is neutral.
- A review is flagged as a mismatch when it has 4–5 stars but negative text, or 1–2 stars but positive text.

## Project structure

```
main.py                    the analyzer: scoring, summary, mismatch check, charts, CLI
sample/sample_reviews.csv  30 short sample reviews to try it on
tests/test_main.py         unit tests and an end-to-end run on the sample
docs/                      charts used in this README
```

## Tests

```bash
pip install pytest
pytest
```

GitHub Actions runs the linter ([ruff](https://docs.astral.sh/ruff/)) and the tests on every push.

Built with Python, pandas, matplotlib and vaderSentiment. MIT licensed.
