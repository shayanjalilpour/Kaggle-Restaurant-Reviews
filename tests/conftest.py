"""Shared pytest fixtures."""

import pandas as pd
import pytest


@pytest.fixture
def sample_reviews_df():
    """Minimal reviews DataFrame mimicking the Kaggle dataset schema."""
    return pd.DataFrame(
        {
            "business_name": ["Restaurant A", "Restaurant B", "Restaurant C"],
            "author_name": ["Alice", "Bob", "Carol"],
            "text": [
                "Absolutely delicious food, will come back!",
                "Terrible service, cold food.",
                "Average experience, nothing special.",
            ],
            "photo": [
                "dataset/taste/img_alice.png",
                "dataset/taste/img_bob.png",
                "dataset/taste/img_carol.png",
            ],
            "rating": [5, 1, 3],
            "rating_category": ["taste", "taste", "taste"],
        }
    )


@pytest.fixture
def mock_analyzer():
    """Callable that mimics a HuggingFace sentiment pipeline."""

    def _analyzer(text, truncation=False, max_length=512):
        positive_keywords = {"delicious", "great", "amazing", "good", "excellent"}
        label = (
            "POSITIVE"
            if any(w in text.lower() for w in positive_keywords)
            else "NEGATIVE"
        )
        return [{"label": label, "score": 0.99}]

    return _analyzer
