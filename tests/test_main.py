"""Unit tests for the review sentiment analyzer."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import analyze, find_mismatches, label, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("score,expected", [(0.05, "positive"), (0.9, "positive"),
                                            (-0.05, "negative"), (-0.6, "negative"),
                                            (0.0, "neutral"), (0.049, "neutral")])
def test_label_uses_vader_thresholds(score, expected):
    assert label(score) == expected


def test_analyze_scores_clear_positive_and_negative_text():
    df = pd.DataFrame({"content": ["I love this, it works perfectly!", "Terrible. It broke and I hate it."]})
    out = analyze(df, "content")
    assert list(out["sentiment"]) == ["positive", "negative"]
    assert {"neg", "neu", "pos", "compound"} <= set(out.columns)


def test_analyze_handles_blank_and_missing_text():
    df = pd.DataFrame({"content": ["", None, "   "]})
    out = analyze(df, "content")
    assert (out["compound"] == 0).all()
    assert (out["sentiment"] == "neutral").all()


def test_summarize_groups_by_rating():
    scored = pd.DataFrame({"rating": [5, 5, 1], "compound": [0.8, 0.6, -0.7],
                           "sentiment": ["positive", "positive", "negative"]})
    summary = summarize(scored, "rating")
    assert summary.loc[5, "reviews"] == 2
    assert summary.loc[5, "avg_compound"] == pytest.approx(0.7)
    assert summary.loc[1, "negative %"] == 100.0


def test_find_mismatches_flags_text_that_disagrees_with_stars():
    scored = pd.DataFrame({"rating": [5, 5, 1, 1, 3],
                           "sentiment": ["positive", "negative", "negative", "positive", "negative"]})
    flagged = find_mismatches(scored, "rating")
    assert list(flagged.index) == [1, 3]


def test_cli_runs_on_sample_data(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "main.py"), str(ROOT / "sample" / "sample_reviews.csv"),
                             "--out", str(tmp_path)], capture_output=True, text=True, check=True)
    assert "Reviews analyzed: 30" in result.stdout
    for name in ["scored_reviews.csv", "sentiment_by_rating.png", "rating_distribution.png"]:
        assert (tmp_path / name).exists()


def test_cli_explains_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("review,stars\nGreat,5\n")
    result = subprocess.run([sys.executable, str(ROOT / "main.py"), str(bad)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Missing column" in result.stderr


def test_word_impact_splits_positive_and_negative_words():
    from main import word_impact

    pos, neg = word_impact(["I love it, great value", "Terrible. I hate it.", "Love love love"])
    assert pos.most_common(1)[0][0] == "love"
    assert {"terrible", "hate"} <= set(neg)
    assert not set(pos) & set(neg)


def test_word_impact_flips_negated_words():
    from main import word_impact

    pos, neg = word_impact(["Not good at all", "No complaints", "Nothing special"])
    assert "good" in neg and "special" in neg
    assert "complaints" in pos
    assert "no" not in neg and "not" not in neg
