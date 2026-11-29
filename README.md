# Review Sentiment Analyzer

[![Tests](https://github.com/LuisSan1077/Review-Sentiment-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/LuisSan1077/Review-Sentiment-analyzer/actions/workflows/tests.yml) ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB) [![Try it live](https://img.shields.io/badge/try%20it-live-FF4B4B?logo=streamlit&logoColor=white)](https://review-sentiment-analyzer-afz4pjcshlndw2bwmyaoku.streamlit.app/)

**Do customers' words match their star ratings?** Upload a CSV of product reviews and this tool scores every review with VADER sentiment analysis, compares sentiment with star ratings, maps the words that push reviews up or down, and flags reviews whose text disagrees with their stars.

**[▶ Try it live](https://review-sentiment-analyzer-afz4pjcshlndw2bwmyaoku.streamlit.app/)**: no install needed. Switch on the sample reviews or upload your own CSV.

![The web interface: headline numbers and sentiment by star rating](docs/app_overview.png)

## Update: November 2026

I first built this as a Python script during my product management internship at AB7 Groupe, to rank products by what customers said about them. After the internship I came back to it to make it easier for employees to use, so you no longer need to know Python to run it:

- **A point-and-click web interface.** Upload a CSV (or try the sample), pick the columns from dropdowns, and get the results, charts and a downloadable scored file in the browser.
- **Word maps** of the strongest positive and negative words, so you can see at a glance what customers praise and what they complain about.
- **Flagged reviews** in their own tab, plus filters to browse reviews by sentiment and star rating.

## Why

Star ratings say *how* customers feel; the text says *why*. Putting the two side by side shows whether a product's 3-star reviews lean negative (a fixable problem worth digging into) or neutral, and surfaces reviews that are miscategorized, like a 2★ review that starts with "Love the idea…".

## Word maps

![Strongest positive and negative words in the sample reviews](docs/word_map.png)

Each word's size is its **impact**: VADER's score for the word (about −4 to +4), added up over every time it appears. A negation in the three words before it flips the score, so "not good" counts against *good*, "nothing special" against *special*, and "no complaints" in favor. The app also lists the top 10 words on each side with their impact.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py          # web interface, opens in your browser
python main.py sample/sample_reviews.csv   # or the command-line version
```

The interface has four tabs: **Overview** (headline numbers, sentiment by star rating, review counts), **Word map**, **Flagged reviews** and **All reviews** (filter by sentiment and stars). Column names are detected automatically for common exports (`content`/`review_body`, `rating`/`stars`, `id`/`review_id`) and can be changed in the sidebar.

![Flagged reviews: text that disagrees with the star rating](docs/app_flagged.png)

### Command-line output on the included sample

(30 short sample reviews written for this demo)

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

Strongest positive words: love, great, good, easy, best, perfectly, awesome, super
Strongest negative words: wrong, broke, hate, praise, disappointed, terrible, unacceptable, damaged

Reviews whose text disagrees with their stars: 2
  [25] 5★ negative: I was wrong to worry, this thing is awesome.
  [26] 2★ positive: Love the idea, hate the execution. Constant connection drops.
```

The two mismatches show where a word-based model struggles: "wrong" and "worry" pull a glowing review negative, and "love" lifts a complaint. That's why flagged reviews are worth reading by hand before acting on the numbers.

It writes to `output/`: `scored_reviews.csv` (every review with `neg`, `neu`, `pos`, `compound` and a `sentiment` label), `sentiment_by_rating.png`, `rating_distribution.png` and `word_map.png`.

## Use your own reviews

Any CSV works as long as it has a text column and a numeric star rating (an ID column is optional in the app). The defaults match exports from the [Amazon Reviews Exporter](https://microsoftedge.microsoft.com/addons/detail/amazon-reviews-exporter-/dkmkebgkmcnfpjbfhhknpggphfgnijop) browser extension. Rows without a numeric rating are skipped and counted, and blank reviews score as neutral. On the command line, point at other columns with:

```bash
python main.py my_reviews.csv --text review_body --rating stars --id review_id --out results --show
```

## How it works

- **VADER** (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based model tuned for short, informal text like reviews. It returns a `compound` score from −1 (most negative) to +1 (most positive).
- Reviews are labeled with VADER's standard cutoffs: compound ≥ 0.05 is positive, ≤ −0.05 is negative, and anything in between is neutral.
- A review is flagged as a mismatch when it has 4–5 stars but negative text, or 1–2 stars but positive text.

## Project structure

```
app.py                     web interface (Streamlit)
main.py                    scoring, summary, mismatch check, word maps, charts, command line
sample/sample_reviews.csv  30 short sample reviews to try it on
tests/                     unit tests, an end-to-end run on the sample, and an interface smoke test
docs/                      images used in this README
```

## Tests

```bash
pip install pytest
pytest
```

GitHub Actions runs the linter ([ruff](https://docs.astral.sh/ruff/)) and the tests on every push.

Built with Python, pandas, matplotlib, vaderSentiment, wordcloud and Streamlit. MIT licensed.
