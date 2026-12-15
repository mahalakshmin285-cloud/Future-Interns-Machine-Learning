
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    CLEANED_DATA_PATH,
    OUTPUT_DIR,
    CATEGORY_COLUMN,
    PRIORITY_COLUMN
)


def perform_eda():

    print("\nStarting Exploratory Data Analysis...")

    df = pd.read_csv(CLEANED_DATA_PATH)

    # Category distribution
    plt.figure(figsize=(10, 6))

    category_counts = df[CATEGORY_COLUMN].value_counts()

    sns.barplot(
        x=category_counts.values,
        y=category_counts.index
    )

    plt.title("Support Ticket Category Distribution")
    plt.xlabel("Number of Tickets")
    plt.ylabel("Ticket Category")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "ticket_category_distribution.png"
    )

    plt.close()

    # Priority distribution
    plt.figure(figsize=(8, 5))

    priority_counts = df[PRIORITY_COLUMN].value_counts()

    sns.barplot(
        x=priority_counts.index,
        y=priority_counts.values
    )

    plt.title("Support Ticket Priority Distribution")
    plt.xlabel("Priority")
    plt.ylabel("Number of Tickets")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "ticket_priority_distribution.png"
    )

    plt.close()

    print("EDA completed!")
    print("Graphs saved in outputs folder.")

    print("\nCategory counts:")
    print(category_counts)

    print("\nPriority counts:")
    print(priority_counts)


if __name__ == "__main__":
    perform_eda()
