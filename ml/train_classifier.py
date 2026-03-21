# SecureDesk AI — ML Classifier Training
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, classification_report
from typing import Tuple

from ml.dataset_loader import load_all_datasets
from ml.dataset_cleaner import clean_dataset
from ml.feature_engineering import prepare_features
from app.config import MODEL_PATH


def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression classifier.
    - C=1.0        : regularisation strength
    - max_iter=500 : enough iterations to converge
    - solver=lbfgs : efficient for small-medium datasets
    """
    print("[INFO] Training Logistic Regression...")
    model = LogisticRegression(
        C           = 1.0,
        max_iter    = 500,
        solver      = "lbfgs",
        random_state= 42,
        n_jobs      = -1,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    """
    Train Random Forest classifier.
    - n_estimators=200 : 200 decision trees
    - max_depth=None   : trees grow until pure
    - n_jobs=-1        : use all CPU cores
    """
    print("[INFO] Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators = 200,
        max_depth    = None,
        random_state = 42,
        n_jobs       = -1,
    )
    model.fit(X_train, y_train)
    return model


def train_linear_svc(X_train, y_train):
    """
    Train LinearSVC classifier.
    - C=0.5      : regularisation strength
    - max_iter=1000 : iterations to converge
    Best for high dimensional sparse TF-IDF features.
    """
    print("[INFO] Training LinearSVC...")
    model = LinearSVC(
        C        = 0.5,
        max_iter = 1000,
        random_state = 42,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test,
                   model_name: str) -> float:
    """
    Evaluate model on test set.
    Returns F1 score.
    """
    predictions = model.predict(X_test)
    f1 = f1_score(y_test, predictions, average="weighted")
    print(f"\n[INFO] {model_name} Results:")
    print(f"[INFO] F1 Score: {f1:.4f}")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Benign", "Injection"]
    ))
    return f1


def train_best_model() -> dict:
    """
    Full training pipeline:
    1. Load datasets from HuggingFace
    2. Clean and preprocess
    3. Extract TF-IDF features
    4. Train 3 models
    5. Select best by F1 score
    6. Save to disk
    """
    print("=" * 60)
    print("SecureDesk AI — ML Classifier Training")
    print("=" * 60)

    # Step 1: Load datasets
    raw_df = load_all_datasets()
    if raw_df.empty:
        print("[ERROR] No data loaded — cannot train")
        return {}

    # Step 2: Clean dataset
    clean_df = clean_dataset(raw_df)
    if clean_df.empty:
        print("[ERROR] No data after cleaning — cannot train")
        return {}

    # Step 3: Prepare features
    X_train, X_test, y_train, y_test, vectorizer = prepare_features(clean_df)

    # Step 4: Train all models
    models = {
        "Logistic Regression": train_logistic_regression(X_train, y_train),
        "Random Forest":       train_random_forest(X_train, y_train),
        "LinearSVC":           train_linear_svc(X_train, y_train),
    }

    # Step 5: Evaluate and select best model
    print("\n" + "=" * 60)
    print("Model Evaluation Results")
    print("=" * 60)

    best_model      = None
    best_model_name = None
    best_f1         = 0.0

    for name, model in models.items():
        f1 = evaluate_model(model, X_test, y_test, name)
        if f1 > best_f1:
            best_f1         = f1
            best_model      = model
            best_model_name = name

    print(f"\n[INFO] Best model: {best_model_name} — F1={best_f1:.4f}")

    # Step 6: Save best model + vectorizer
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model":      best_model,
            "vectorizer": vectorizer,
            "model_name": best_model_name,
            "f1_score":   best_f1,
        }, f)

    print(f"[INFO] Model saved to {MODEL_PATH}")
    print("=" * 60)

    return {
        "best_model":  best_model_name,
        "f1_score":    best_f1,
        "model_path":  MODEL_PATH,
        "vocab_size":  len(vectorizer.vocabulary_),
        "train_size":  X_train.shape[0],
        "test_size":   X_test.shape[0],
    }