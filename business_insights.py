
import pandas as pd

from config import DATA_FILE, OUTPUT_DIR

def generate_business_insights():

    df = pd.read_csv(DATA_FILE)

    # Historical sales summary
    store_summary = df.groupby("Store").agg(
        Total_Sales=("Weekly_Sales", "sum"),
        Average_Weekly_Sales=("Weekly_Sales", "mean")
    ).reset_index()

    highest = store_summary.loc[
        store_summary["Total_Sales"].idxmax()
    ]

    lowest = store_summary.loc[
        store_summary["Total_Sales"].idxmin()
    ]

    print("\nBUSINESS INSIGHTS")

    print("Highest Sales Store:", int(highest["Store"]))
    print("Highest Total Sales:", round(highest["Total_Sales"], 2))

    print("Lowest Sales Store:", int(lowest["Store"]))
    print("Lowest Total Sales:", round(lowest["Total_Sales"], 2))

    print(
        "Average Weekly Sales:",
        round(df["Weekly_Sales"].mean(), 2)
    )

    # Holiday comparison
    holiday_sales = df.groupby(
        "Holiday_Flag"
    )["Weekly_Sales"].mean()

    print(
        "Non-Holiday Average Sales:",
        round(holiday_sales.loc[0], 2)
    )

    print(
        "Holiday Average Sales:",
        round(holiday_sales.loc[1], 2)
    )

    # Future forecast summary
    forecast_df = pd.read_csv(
        f"{OUTPUT_DIR}/future_sales_forecast.csv"
    )

    forecast_summary = forecast_df.groupby(
        "Store"
    )["Predicted_Sales"].sum().reset_index()

    forecast_summary = forecast_summary.sort_values(
        "Predicted_Sales", ascending=False
    )

    print("\nTOP 5 STORES BY FORECASTED SALES")
    print(forecast_summary.head())

    # Save summaries
    store_summary.to_csv(
        f"{OUTPUT_DIR}/store_business_summary.csv",
        index=False
    )

    forecast_summary.to_csv(
        f"{OUTPUT_DIR}/store_forecast_summary.csv",
        index=False
    )

    print("\nBusiness insights saved successfully!")


if __name__ == "__main__":
    generate_business_insights()
