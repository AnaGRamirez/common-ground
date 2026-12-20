"""Prepare processed travel data for neural network training."""

from pathlib import Path
import pandas as pd
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
NUM_DESTINATIONS = 1486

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


def one_hot_encode(destination_ids, num_destinations):
    """Convert destination IDs into one-hot encoded vectors."""
    encoded = np.zeros(
        (len(destination_ids), num_destinations),
        dtype=np.float32
    )

    encoded[np.arange(len(destination_ids)), destination_ids] = 1

    return encoded

def create_batches(
    questionnaire_features,
    destination_ids,
    labels,
    batch_size=128,
    shuffle=True
):
    """Generate batches of model inputs and target labels."""
    num_samples = len(labels)
    indices = np.arange(num_samples)

    if shuffle:
        np.random.shuffle(indices)

    for start in range(0, num_samples, batch_size):
        batch_indices = indices[start:start + batch_size]

        questionnaire_batch = questionnaire_features[batch_indices]
        destination_batch = destination_ids[batch_indices]
        y_batch = labels[batch_indices]

        encoded_destinations = one_hot_encode(
            destination_batch,
            NUM_DESTINATIONS
        )

        X_batch = np.concatenate(
            (questionnaire_batch, encoded_destinations),
            axis=1
        )

        yield X_batch, y_batch

if __name__ == "__main__":
    train = load_dataset("train.csv")

    questionnaire_features, destination_ids, labels = extract_features(train)

    batches = create_batches(
        questionnaire_features,
        destination_ids,
        labels,
        batch_size=128,
        shuffle=False
    )

    X_batch, y_batch = next(batches)

    print("Input shape:", X_batch.shape)
    print("Label shape:", y_batch.shape)
    print("Input dtype:", X_batch.dtype)
    print("Label dtype:", y_batch.dtype)

    print("\nOriginal destination IDs:", destination_ids[:5])
    print("Encoded destination IDs:", X_batch[:5, 37:].argmax(axis=1))
    print("First five labels:", y_batch[:5])