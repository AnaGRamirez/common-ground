"""Prepare Stravl travel preference data for model training."""

from pathlib import Path
import ast
import pandas as pd
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"

# Questionnaire options selected for the baseline model.
FORM_OPTIONS = {
    "form_a": ["0", "1", "2", "3"],
    "form_b": ["0", "1", "2", "3"],
    "form_c": ["0", "1", "2", "3"],
    "form_f": ["0", "1", "2", "3", "4", "5", "6", "7"],
    "form_g": ["0", "1", "2", "3", "4", "5", "6", "7"],
    "form_h": ["0", "1", "2"],
    "form_i": ["0", "1", "2"],
    "form_j": ["0", "1", "2"]
}

MODEL_FORM_COLUMNS = list(FORM_OPTIONS.keys())

SWIPE_LABELS = {
    "no_swipes": 0,
    "maybe_swipes": 1,
    "yes_swipes": 2
}

SWIPE_COLUMNS = list(SWIPE_LABELS.keys())

# Dataset splitting configuration.
TRAIN_RATIO = 0.8
VALIDATION_RATIO = 0.1
RANDOM_SEED = 42


def load_data():
    """Load the raw Stravl dataset into a Pandas DataFrame."""
    return pd.read_csv(
        RAW_DATA_DIR / "Stravl_Travel_Preference_Data.csv"
    )


def load_destinations():
    """Load the ordered list of destination names."""
    with open(RAW_DATA_DIR / "destination_ids.txt", encoding="utf-8") as file:
        return file.read().splitlines()


def select_columns(df):
    """Retain relevant columns and rename id to record_id."""
    columns = ["id"] + MODEL_FORM_COLUMNS + SWIPE_COLUMNS

    return df[columns].rename(columns={"id": "record_id"}).copy()


def parse_list(value):
    """Convert a string into a Python literal, preserving missing values as None."""
    if pd.isna(value):
        return None

    return ast.literal_eval(value)


def parse_columns(df):
    """Convert questionnaire responses and swipe strings into Python lists."""
    df = df.copy()

    for column in MODEL_FORM_COLUMNS + SWIPE_COLUMNS:
        df[column] = df[column].apply(parse_list)

    return df


def clean_data(df):
    """Remove records with missing questionnaire features and reset the index."""
    return df.dropna(subset=MODEL_FORM_COLUMNS).reset_index(drop=True)


def clean_swipes(yes, no, maybe):
    """Remove duplicate swipes and destinations with conflicting labels."""
    yes = set(yes)
    no = set(no)
    maybe = set(maybe)

    conflicts = (yes & no) | (yes & maybe) | (no & maybe)

    yes = yes - conflicts
    no = no - conflicts
    maybe = maybe - conflicts

    return sorted(yes), sorted(no), sorted(maybe)


def clean_all_swipes(df):
    """Remove duplicate and conflicting swipes from all questionnaires."""
    df = df.copy()

    for index, row in df.iterrows():
        yes, no, maybe = clean_swipes(
            row["yes_swipes"],
            row["no_swipes"],
            row["maybe_swipes"]
        )

        df.at[index, "yes_swipes"] = yes
        df.at[index, "no_swipes"] = no
        df.at[index, "maybe_swipes"] = maybe

    return df


def expand_swipes(df):
    """Transform questionnaires into individual destination interactions."""
    expanded = []

    for column, label in SWIPE_LABELS.items():
        columns = ["record_id"] + MODEL_FORM_COLUMNS + [column]

        interactions = df[columns].copy()
        interactions = interactions.explode(column)
        interactions = interactions.dropna(subset=[column])

        interactions = interactions.rename(
            columns={column: "destination_id"}
        )

        interactions["label"] = label

        expanded.append(interactions)

    result = pd.concat(expanded, ignore_index=True)
    result["destination_id"] = result["destination_id"].astype(int)

    return result


def encode_features(df):
    """Encode questionnaire responses as binary numerical features."""
    encoded = {}

    for column, options in FORM_OPTIONS.items():
        for option in options:
            feature_name = f"{column}_{option}"

            encoded[feature_name] = df[column].apply(
                lambda response: int(option in response)
            )

    features = pd.DataFrame(encoded, index=df.index)
    metadata = df[["record_id", "destination_id", "label"]]

    return pd.concat([metadata, features], axis=1)


def split_data(df):
    """Split destination interactions by unique questionnaire IDs."""
    record_ids = np.array(df["record_id"].unique(), copy=True)

    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(record_ids)

    train_end = int(len(record_ids) * TRAIN_RATIO)

    validation_end = train_end + int(
        len(record_ids) * VALIDATION_RATIO
    )

    train_ids = record_ids[:train_end]
    validation_ids = record_ids[train_end:validation_end]
    test_ids = record_ids[validation_end:]

    train = df[df["record_id"].isin(train_ids)]
    validation = df[df["record_id"].isin(validation_ids)]
    test = df[df["record_id"].isin(test_ids)]

    return train, validation, test


def validate_splits(train, validation, test, df):
    """Verify that dataset splits are disjoint and preserve all interactions."""
    train_ids = set(train["record_id"])
    validation_ids = set(validation["record_id"])
    test_ids = set(test["record_id"])

    assert train_ids.isdisjoint(validation_ids), \
        "Training and validation records overlap."

    assert train_ids.isdisjoint(test_ids), \
        "Training and testing records overlap."

    assert validation_ids.isdisjoint(test_ids), \
        "Validation and testing records overlap."

    assert len(train) + len(validation) + len(test) == len(df), \
        "Interactions were lost or duplicated during splitting."

    print("All dataset split checks passed.")


def save_data(df, filename):
    """Save a DataFrame to the processed data directory."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_DATA_DIR / filename, index=False)


def save_destinations():
    """Save the mapping between destination IDs and destination names."""
    destinations = load_destinations()

    df = pd.DataFrame({
        "destination_id": range(len(destinations)),
        "destination_name": destinations
    })

    save_data(df, "destinations.csv")


if __name__ == "__main__":
    df = load_data()
    df = select_columns(df)
    df = parse_columns(df)
    df = clean_data(df)
    df = clean_all_swipes(df)

    save_data(df, "cleaned_questionnaires.csv")

    df = expand_swipes(df)
    df = encode_features(df)

    save_data(df, "encoded_interactions.csv")

    train, validation, test = split_data(df)

    validate_splits(train, validation, test, df)

    save_data(train, "train.csv")
    save_data(validation, "validation.csv")
    save_data(test, "test.csv")

    save_destinations()

    print("Training shape:", train.shape)
    print("Validation shape:", validation.shape)
    print("Testing shape:", test.shape)

    print("Preprocessing completed successfully.")