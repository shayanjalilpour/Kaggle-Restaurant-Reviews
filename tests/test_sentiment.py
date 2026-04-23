"""Tests for src/sentiment_analysis.py."""

import pandas as pd
import pytest

from src.sentiment_analysis import (
    classify_sentiment,
    add_sentiment_column,
    compute_correlation,
)


class TestClassifySentiment:
    def test_positive_label_returns_one(self, mock_analyzer):
        score = classify_sentiment("great delicious food", mock_analyzer)
        assert score == 1

    def test_negative_label_returns_zero(self, mock_analyzer):
        score = classify_sentiment("terrible cold soup", mock_analyzer)
        assert score == 0

    def test_return_type_is_int(self, mock_analyzer):
        result = classify_sentiment("some text", mock_analyzer)
        assert isinstance(result, int)

    def test_only_zero_or_one(self, mock_analyzer):
        for text in ("amazing meal", "awful place", "ok food"):
            result = classify_sentiment(text, mock_analyzer)
            assert result in (0, 1)


class TestAddSentimentColumn:
    def test_column_added(self, sample_reviews_df, mock_analyzer):
        result = add_sentiment_column(sample_reviews_df, mock_analyzer)
        assert "sentiment_encoded" in result.columns

    def test_positive_review_encoded_correctly(self, sample_reviews_df, mock_analyzer):
        result = add_sentiment_column(sample_reviews_df, mock_analyzer)
        # "Absolutely delicious food, will come back!" should be POSITIVE
        assert result["sentiment_encoded"].iloc[0] == 1

    def test_negative_review_encoded_correctly(self, sample_reviews_df, mock_analyzer):
        result = add_sentiment_column(sample_reviews_df, mock_analyzer)
        # "Terrible service, cold food." — no positive keywords → NEGATIVE
        assert result["sentiment_encoded"].iloc[1] == 0

    def test_values_are_binary(self, sample_reviews_df, mock_analyzer):
        result = add_sentiment_column(sample_reviews_df, mock_analyzer)
        assert set(result["sentiment_encoded"].unique()).issubset({0, 1})

    def test_does_not_mutate_original(self, sample_reviews_df, mock_analyzer):
        _ = add_sentiment_column(sample_reviews_df, mock_analyzer)
        assert "sentiment_encoded" not in sample_reviews_df.columns


class TestComputeCorrelation:
    def test_perfect_positive_correlation(self):
        df = pd.DataFrame(
            {"sentiment_encoded": [0, 0, 1, 1], "rating_encoded": [0, 0, 1, 1]}
        )
        assert compute_correlation(df) == pytest.approx(1.0)

    def test_perfect_negative_correlation(self):
        df = pd.DataFrame(
            {"sentiment_encoded": [0, 0, 1, 1], "rating_encoded": [1, 1, 0, 0]}
        )
        assert compute_correlation(df) == pytest.approx(-1.0)

    def test_returns_float(self):
        df = pd.DataFrame(
            {"sentiment_encoded": [1, 0, 1, 0], "rating_encoded": [1, 0, 0, 1]}
        )
        result = compute_correlation(df)
        assert isinstance(result, float)

    def test_correlation_range(self):
        df = pd.DataFrame(
            {"sentiment_encoded": [1, 0, 1, 1, 0], "rating_encoded": [1, 0, 1, 0, 1]}
        )
        result = compute_correlation(df)
        assert -1.0 <= result <= 1.0
