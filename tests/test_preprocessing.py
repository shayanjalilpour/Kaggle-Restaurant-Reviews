"""Tests for src/data_preprocessing.py."""

import pandas as pd
import pytest

from src.data_preprocessing import (
    build_image_paths,
    encode_rating,
    add_rating_encoding,
)


class TestEncodeRating:
    def test_low_ratings_map_to_zero(self):
        for r in (1, 2, 3):
            assert encode_rating(r) == 0, f"Rating {r} should encode to 0"

    def test_high_ratings_map_to_one(self):
        for r in (4, 5):
            assert encode_rating(r) == 1, f"Rating {r} should encode to 1"

    def test_boundary_three(self):
        assert encode_rating(3) == 0

    def test_boundary_four(self):
        assert encode_rating(4) == 1


class TestAddRatingEncoding:
    def test_column_is_added(self, sample_reviews_df):
        result = add_rating_encoding(sample_reviews_df)
        assert "rating_encoded" in result.columns

    def test_correct_values(self, sample_reviews_df):
        result = add_rating_encoding(sample_reviews_df)
        expected = [1, 0, 0]  # ratings 5, 1, 3
        assert list(result["rating_encoded"]) == expected

    def test_does_not_mutate_original(self, sample_reviews_df):
        _ = add_rating_encoding(sample_reviews_df)
        assert "rating_encoded" not in sample_reviews_df.columns

    def test_handles_all_high_ratings(self):
        df = pd.DataFrame({"rating": [4, 4, 5, 5]})
        result = add_rating_encoding(df)
        assert all(result["rating_encoded"] == 1)

    def test_handles_all_low_ratings(self):
        df = pd.DataFrame({"rating": [1, 2, 3]})
        result = add_rating_encoding(df)
        assert all(result["rating_encoded"] == 0)


class TestBuildImagePaths:
    def test_paths_are_constructed(self, sample_reviews_df):
        result = build_image_paths(sample_reviews_df, "/data/taste")
        assert "image_path" in result.columns

    def test_path_values_are_correct(self, sample_reviews_df):
        result = build_image_paths(sample_reviews_df, "/data/taste")
        assert result["image_path"].iloc[0] == "/data/taste/img_alice.png"
        assert result["image_path"].iloc[1] == "/data/taste/img_bob.png"

    def test_nested_photo_paths_use_basename_only(self):
        df = pd.DataFrame({"photo": ["a/b/c/photo.png"]})
        result = build_image_paths(df, "/images")
        assert result["image_path"].iloc[0] == "/images/photo.png"

    def test_does_not_mutate_original(self, sample_reviews_df):
        _ = build_image_paths(sample_reviews_df, "/data")
        assert "image_path" not in sample_reviews_df.columns
