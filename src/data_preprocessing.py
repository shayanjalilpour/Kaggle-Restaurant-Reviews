"""Data loading and preprocessing utilities."""

import os
import pandas as pd
from PIL import Image


def load_reviews(base_dir: str, category: str = "taste") -> pd.DataFrame:
    """Load reviews CSV and filter by rating_category."""
    reviews_file = os.path.join(base_dir, "reviews.csv")
    df = pd.read_csv(reviews_file)
    return df[df["rating_category"] == category].copy()


def encode_rating(rating: int) -> int:
    """Binary-encode star rating: 1-3 → 0 (low), 4-5 → 1 (high)."""
    return 0 if rating <= 3 else 1


def add_rating_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a new rating_encoded column."""
    df = df.copy()
    df["rating_encoded"] = df["rating"].apply(encode_rating)
    return df


def build_image_paths(df: pd.DataFrame, image_dir: str) -> pd.DataFrame:
    """Return a copy of df with a new image_path column built from photo filenames."""
    df = df.copy()
    df["image_path"] = df["photo"].apply(
        lambda x: os.path.join(image_dir, os.path.basename(x))
    )
    return df


def resize_images(image_dir: str, target_size: tuple = (224, 224)) -> None:
    """Resize all PNG images in image_dir (in-place) to target_size."""
    for root, _, files in os.walk(image_dir):
        for filename in files:
            if not filename.lower().endswith(".png"):
                continue
            path = os.path.join(root, filename)
            try:
                with Image.open(path) as img:
                    resized = img.resize(target_size)
                    if resized.mode != "RGB":
                        resized = resized.convert("RGB")
                    resized.save(path)
            except Exception as exc:
                print(f"Could not process {filename}: {exc}")
