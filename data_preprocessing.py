
import pandas as pd
from config import DATA_FILE, OUTPUT_DIR

def preprocess_data():

    df = pd.read_csv(DATA_FILE)

    df["Date"] = pd.to_datetime(
        df["Date"], format="%d-%m-%Y"
    )

    df = df.drop_duplicates()
    df = df.sort_values(["Store", "Date"])

    # Time-based features
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Day"] = df["Date"].dt.day

    # Previous sales features
    df["Previous_Week_Sales"] = (
        df.groupby("Store")["Weekly_Sales"].shift(1)
    )

    df["Previous_2_Week_Sales"] = (
        df.groupby("Store")["Weekly_Sales"].shift(2)
    )

    df["Previous_4_Week_Sales"] = (
        df.groupby("Store")["Weekly_Sales"].shift(4)
    )

    df = df.dropna().copy()

    df.to_csv(
        f"{OUTPUT_DIR}/walmart_prepared.csv",
        index=False
    )

    print("Data preprocessing completed!")
    print("Prepared dataset shape:", df.shape)

    return df


if __name__ == "__main__":
    preprocess_data()
