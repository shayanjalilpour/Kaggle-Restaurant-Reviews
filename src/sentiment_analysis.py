"""Sentiment analysis utilities using Hugging Face Transformers."""

import pandas as pd
from transformers import pipeline

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


def build_sentiment_pipeline():
    """Load and return the DistilBERT SST-2 sentiment pipeline."""
    return pipeline("sentiment-analysis", model=MODEL_NAME)


def classify_sentiment(text: str, analyzer) -> int:
    """
    Return 1 (POSITIVE) or 0 (NEGATIVE) for the given text.

    DistilBERT SST-2 only emits POSITIVE / NEGATIVE labels; text is truncated
    to the model's 512-token limit to avoid tokenizer warnings.
    """
    result = analyzer(text, truncation=True, max_length=512)
    return 1 if result[0]["label"] == "POSITIVE" else 0


def add_sentiment_column(df: pd.DataFrame, analyzer) -> pd.DataFrame:
    """Return a copy of df with a new sentiment_encoded column (0/1)."""
    df = df.copy()
    df["sentiment_encoded"] = df["text"].apply(
        lambda t: classify_sentiment(t, analyzer)
    )
    return df


def compute_correlation(df: pd.DataFrame) -> float:
    """Return Pearson correlation between sentiment_encoded and rating_encoded."""
    return df["sentiment_encoded"].corr(df["rating_encoded"])
