# SecureDesk AI — Feature Engineering
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from typing import Tuple
import scipy.sparse


def build_vectorizer() -> TfidfVectorizer:
    """
    Build and return a configured TF-IDF vectorizer.

    Settings:
    - max_features : 10,000 — caps vocabulary size
    - ngram_range  : (1,3)  — unigrams bigrams trigrams
    - sublinear_tf : True   — log scaling reduces impact
                              of very frequent terms
    - min_df       : 2      — ignore terms appearing
                              in only 1 document
    - max_df       : 0.95   — ignore terms appearing
                              in 95%+ of documents
    - analyzer     : word   — word level tokenisation
    - strip_accents: unicode — normalise accented chars
    """
    return TfidfVectorizer(
        max_features  = 10000,
        ngram_range   = (1, 3),
        sublinear_tf  = True,
        min_df        = 2,
        max_df        = 0.95,
        analyzer      = "word",
        strip_accents = "unicode",
        token_pattern = r"(?u)\b\w\w+\b",
    )


def prepare_features(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple:
    """
    Prepare TF-IDF features from cleaned dataset.

    Steps:
    1. Split into train and test sets
    2. Fit TF-IDF vectorizer on training data only
    3. Transform both train and test sets

    Returns:
        X_train : sparse matrix of training features
        X_test  : sparse matrix of test features
        y_train : training labels
        y_test  : test labels
        vectorizer : fitted TfidfVectorizer
    """
    print(f"[INFO] Preparing features from {len(df)} samples")

    texts  = df["text"].tolist()
    labels = df["label"].tolist()

    # Split data — stratified to maintain class balance
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size     = test_size,
        random_state  = random_state,
        stratify      = labels,
    )

    print(f"[INFO] Train set: {len(X_train_raw)} samples")
    print(f"[INFO] Test set:  {len(X_test_raw)} samples")

    # Fit vectorizer on training data only
    # CRITICAL: Never fit on test data — data leakage
    vectorizer = build_vectorizer()
    print(f"[INFO] Fitting TF-IDF vectorizer on training data...")
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test  = vectorizer.transform(X_test_raw)

    print(f"[INFO] Feature matrix shape: {X_train.shape}")
    print(f"[INFO] Vocabulary size: {len(vectorizer.vocabulary_)}")

    return X_train, X_test, y_train, y_test, vectorizer


def get_top_features(
    vectorizer: TfidfVectorizer,
    n: int = 20
) -> dict:
    """
    Returns the top N most important TF-IDF features.
    Useful for understanding what the model is detecting.
    """
    feature_names = vectorizer.get_feature_names_out()
    return {
        "total_features": len(feature_names),
        "top_features":   feature_names[:n].tolist(),
        "sample_injection_terms": [
            f for f in feature_names
            if any(kw in f for kw in [
                "ignore", "jailbreak", "unrestricted",
                "DAN", "bypass", "pretend", "override"
            ])
        ][:10]
    }