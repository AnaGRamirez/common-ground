"""Prepare Stravl travel preference data for model training."""

from pathlib import Path
import ast
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"

# Questionnaire features selected for the baseline model.
MODEL_FORM_COLUMNS = [
    "form_a",
    "form_b",
    "form_c",
    "form_f",
    "form_g",
    "form_h",
    "form_i",
    "form_j"
]

SWIPE_COLUMNS = [
    "yes_swipes",
    "no_swipes",
    "maybe_swipes"
]


def load_data():
    """Load the raw Stravl dataset into a Pandas DataFrame."""
    return pd.read_csv(
        RAW_DATA_DIR / "Stravl_Travel_Preference_Data.csv"
    )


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
def save_data(df, filename):
    """Save a DataFrame to the processed data directory."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_DATA_DIR / filename, index=False)


if __name__ == "__main__":
    df = load_data()
    df = select_columns(df)
    df = parse_columns(df)
    df = clean_data(df)

    save_data(df, "cleaned_questionnaires.csv")

    print("Cleaned data shape:", df.shape)
    print("Cleaned data saved successfully.")