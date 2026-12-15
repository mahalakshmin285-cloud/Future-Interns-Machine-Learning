
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import DATA_FILE, OUTPUT_DIR

def perform_eda():

    df = pd.read_csv(DATA_FILE)

    # Graph 1: Sales distribution
    plt.figure(figsize=(10, 5))
    sns.histplot(df["Weekly_Sales"], kde=True)
    plt.title("Walmart Weekly Sales Distribution")
    plt.xlabel("Weekly Sales")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/sales_distribution.png")
    plt.close()

    # Graph 2: Sales by store
    store_sales = df.groupby("Store")["Weekly_Sales"].sum()

    plt.figure(figsize=(12, 5))
    store_sales.plot(kind="bar")
    plt.title("Total Sales by Store")
    plt.xlabel("Store")
    plt.ylabel("Total Sales")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/store_sales.png")
    plt.close()

    # Graph 3: Holiday sales
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        x="Holiday_Flag",
        y="Weekly_Sales",
        data=df
    )
    plt.title("Holiday vs Non-Holiday Sales")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/holiday_sales.png")
    plt.close()

    print("EDA graphs created successfully!")


if __name__ == "__main__":
    perform_eda()
