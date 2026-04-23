from setuptools import setup, find_packages

setup(
    name="restaurant-reviews-analysis",
    version="1.0.0",
    description="Sentiment analysis and image classification on restaurant reviews",
    author="Shayan Jalilpour",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.23.0",
        "pandas>=1.5.0",
        "transformers>=4.30.0",
        "tensorflow>=2.13.0",
        "Pillow>=10.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "scikit-learn>=1.3.0",
    ],
)
