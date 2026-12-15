
import pandas as pd
import re

from config import (
    DATASET_PATH,
    CLEANED_DATA_PATH,
    TEXT_COLUMNS,
    CATEGORY_COLUMN,
    PRIORITY_COLUMN
)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_data():

    print("\nLoading dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    # Remove spaces from column names
    df.columns = df.columns.str.strip()

    print("Original dataset shape:", df.shape)
    print("Available columns:", df.columns.tolist())

    # Check required columns
    required_columns = TEXT_COLUMNS + [CATEGORY_COLUMN, PRIORITY_COLUMN]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Required columns are missing: "
            + ", ".join(missing_columns)
            + ". Please check your CSV headers."
        )

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove rows with missing required values
    df = df.dropna(subset=required_columns)

    # Combine subject and description
    df["Ticket_Text"] = (
        df["Ticket Subject"].astype(str) + " " +
        df["Ticket Description"].astype(str)
    )

    # Clean text
    df["Ticket_Text"] = df["Ticket_Text"].apply(clean_text)

    # Remove empty text
    df = df[df["Ticket_Text"].str.len() > 0]

    # Convert Critical priority into High
    df[PRIORITY_COLUMN] = (
        df[PRIORITY_COLUMN]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Critical": "High"})
    )

    # Keep only the required priority classes
    df = df[
        df[PRIORITY_COLUMN].isin(["High", "Medium", "Low"])
    ]

    # Remove rows without category labels
    df[CATEGORY_COLUMN] = df[CATEGORY_COLUMN].astype(str).str.strip()

    df = df[
        df[CATEGORY_COLUMN].str.len() > 0
    ]

    # Save cleaned dataset
    df.to_csv(CLEANED_DATA_PATH, index=False)

    print("\nData preprocessing completed!")
    print("Cleaned dataset shape:", df.shape)
    print("Saved file:", CLEANED_DATA_PATH)

    print("\nTicket categories:")
    print(df[CATEGORY_COLUMN].value_counts())

    print("\nTicket priorities:")
    print(df[PRIORITY_COLUMN].value_counts())

    return df


if __name__ == "__main__":
    preprocess_data()
