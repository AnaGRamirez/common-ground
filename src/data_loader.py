"""Prepare processed travel data for neural network training."""

from pathlib import Path
import pandas as pd
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"


def load_dataset(filename):
    """Load a processed dataset from a CSV file."""
    return pd.read_csv(PROCESSED_DATA_DIR / filename)


def extract_features(df):
    """Separate questionnaire features, destination IDs, and target labels."""
    feature_columns = [
        column for column in df.columns
        if column.startswith("form_")
    ]

    questionnaire_features = df[feature_columns].to_numpy(
        dtype=np.float32
    )

    destination_ids = df["destination_id"].to_numpy(
        dtype=np.int64
    )

    labels = df["label"].to_numpy(
        dtype=np.int64
    )

    return questionnaire_features, destination_ids, labels


if __name__ == "__main__":
    train = load_dataset("train.csv")

    questionnaire_features, destination_ids, labels = extract_features(train)

    print("Questionnaire shape:", questionnaire_features.shape)
    print("Destination IDs shape:", destination_ids.shape)
    print("Labels shape:", labels.shape)

    print("\nFirst questionnaire:", questionnaire_features[0])
    print("First destination ID:", destination_ids[0])
    print("First label:", labels[0])