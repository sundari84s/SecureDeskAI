# SecureDesk AI — Dataset Cleaner
import os
import re
import pandas as pd
from app.config import RAW_DATA_PATH, PROCESSED_DATA_PATH


def clean_text(text: str) -> str:
    """
    Clean and normalise a single text string.
    - Lowercase
    - Remove excess whitespace
    - Remove control characters
    - Truncate to 512 characters
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

    # Normalise whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Truncate to 512 characters
    text = text[:512]

    return text


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and deduplicate a dataset DataFrame.
    Returns cleaned DataFrame with columns: text, label
    """
    print(f"[INFO] Cleaning dataset — {len(df)} samples")

    # Drop rows with missing values
    df = df.dropna(subset=["text", "label"])
    print(f"[INFO] After dropping nulls — {len(df)} samples")

    # Clean text
    df["text"] = df["text"].apply(clean_text)

    # Remove empty texts
    df = df[df["text"].str.len() > 10]
    print(f"[INFO] After removing short texts — {len(df)} samples")

    # Ensure labels are 0 or 1
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["text"])
    after  = len(df)
    print(f"[INFO] Removed {before - after} duplicates — {after} samples remaining")

    # Shuffle dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Print final class distribution
    print(f"[INFO] Final class distribution:")
    print(df["label"].value_counts().to_string())
    print(f"[INFO] Injection rate: "
          f"{df['label'].mean()*100:.1f}%")

    return df


def load_and_clean() -> pd.DataFrame:
    """
    Load raw dataset from disk, clean it,
    and save processed version.
    """
    # Load raw data
    if not os.path.exists(RAW_DATA_PATH):
        print(f"[ERROR] Raw dataset not found at {RAW_DATA_PATH}")
        print(f"[ERROR] Run dataset_loader.py first")
        return pd.DataFrame(columns=["text", "label"])

    print(f"[INFO] Loading raw dataset from {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH)

    # Clean
    df = clean_dataset(df)

    # Save processed data
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"[INFO] Cleaned dataset saved to {PROCESSED_DATA_PATH}")

    return df