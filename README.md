# Restaurant Reviews — Sentiment Analysis & Image Classification

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange?logo=tensorflow)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![License](https://img.shields.io/badge/License-Apache%202.0-green)
![Tests](https://img.shields.io/badge/Tests-Passing-brightgreen)

A multi-modal machine learning pipeline that combines **NLP sentiment analysis** and **computer vision** to understand restaurant reviews from the [Google Maps Restaurant Reviews](https://www.kaggle.com/datasets/denizbilginn/google-maps-restaurant-reviews) dataset.

---

## Overview

The project answers a practical question:

> *Can the sentiment expressed in a customer's written review be predicted from a photo of the food alone?*

The pipeline proceeds in three stages:

```
Raw Reviews (text + images + star ratings)
      │
      ├─── [Stage 1: NLP] ──────────────────────────────────────────────┐
      │    DistilBERT (SST-2)                                           │
      │    Review text ──► POSITIVE / NEGATIVE ──► sentiment_encoded   │
      │                                                                 │
      ├─── [Stage 2: Correlation] ──────────────────────────────────────┤
      │    Pearson correlation between sentiment_encoded                │
      │    and binary star-rating encoding                              │
      │                                                                 │
      └─── [Stage 3: Computer Vision] ──────────────────────────────────┘
           Custom VGG-style CNN
           Food photo ──► Predicted sentiment (0 / 1)
```

---

## Results

| Metric | Value |
|--------|-------|
| NLP sentiment ↔ star rating correlation | ~0.50 |
| NLP ↔ rating label agreement rate | ~75% |
| CNN image classifier validation accuracy | ~70% |

A moderate NLP–rating correlation confirms that DistilBERT captures genuine food-sentiment signals.  
The CNN meaningfully surpasses the 50% random baseline, showing that visual features do correlate with dining sentiment — even without any domain-specific fine-tuning.

---

## Project Structure

```
├── Restaurant_Reviews_Analysis.ipynb  # Main notebook (clean, fully documented)
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py          # Data loading, encoding, image path helpers
│   ├── sentiment_analysis.py          # DistilBERT wrapper and correlation utils
│   └── image_classifier.py            # CNN definition and data-generator factory
├── tests/
│   ├── conftest.py                    # Shared pytest fixtures
│   ├── test_preprocessing.py
│   ├── test_sentiment.py
│   └── test_model.py
├── requirements.txt
├── setup.py
├── pytest.ini
└── LICENSE
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/shayanjalilpour/kaggle-restaurant-reviews.git
cd kaggle-restaurant-reviews
pip install -r requirements.txt
pip install -e .          # installs the src/ package in editable mode
```

### 2. Set up Kaggle credentials

Create `~/.kaggle/kaggle.json` with your API token (from **kaggle.com → Account → Create New API Token**):

```json
{"username": "your_username", "key": "your_api_key"}
```

```bash
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Run the notebook

```bash
jupyter notebook Restaurant_Reviews_Analysis.ipynb
```

The first cell will download the dataset automatically.

### 4. Run the tests

```bash
pytest
```

Expected output:

```
tests/test_preprocessing.py ............   [ 12 tests ]
tests/test_sentiment.py ..........         [  9 tests ]
tests/test_model.py ..........             [ 10 tests ]
========= 31 passed =========
```

---

## Model Architecture

```
Input (224 × 224 × 3)
    │
    ├── Conv2D(64, 3×3, relu)  → MaxPool(2×2)   → 111 × 111 × 64
    ├── Conv2D(128, 3×3, relu) → MaxPool(2×2)   →  54 ×  54 × 128
    ├── Conv2D(256, 3×3, relu) → MaxPool(2×2)   →  26 ×  26 × 256
    ├── Conv2D(512, 3×3, relu) → MaxPool(2×2)   →  12 ×  12 × 512
    │
    ├── Flatten → 73,728
    ├── Dense(256, relu)
    ├── Dropout(0.5)
    └── Dense(1, sigmoid)       → Binary output

Total parameters: ~20.4 M
Optimizer: Adam (lr=0.001) | Loss: Binary cross-entropy
```

---

## Dataset

**Google Maps Restaurant Reviews**  
Source: [kaggle.com/datasets/denizbilginn/google-maps-restaurant-reviews](https://www.kaggle.com/datasets/denizbilginn/google-maps-restaurant-reviews)

| Split | Samples |
|-------|---------|
| Training (80%) | 264 |
| Validation (20%) | 66 |
| **Total** | **330** |

Each record contains: business name, reviewer name, review text, food photo path, star rating (1–5), and rating category (taste, menu, indoor/outdoor atmosphere).

---

## Technologies

| Category | Library |
|----------|---------|
| NLP | Hugging Face `transformers` — DistilBERT SST-2 |
| Deep Learning | TensorFlow / Keras |
| Data | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Image Processing | Pillow |
| Dataset Download | opendatasets |
| Testing | pytest |

---

## License

This project is licensed under the **Apache 2.0 License** — see [LICENSE](LICENSE) for details.
