
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from config import (
    DATA_FILE, OUTPUT_DIR, FEATURES, FORECAST_WEEKS
)

def forecast_future_sales():

    df = pd.read_csv(DATA_FILE)

    df["Date"] = pd.to_datetime(
        df["Date"], format="%d-%m-%Y"
    )

    model = joblib.load(
        f"{OUTPUT_DIR}/sales_model.pkl"
    )

    last_date = df["Date"].max()
    future_predictions = []

    for store in sorted(df["Store"].unique()):

        store_data = df[
            df["Store"] == store
        ].sort_values("Date")

        sales_history = store_data[
            "Weekly_Sales"
        ].tolist()

        latest = store_data.iloc[-1]

        for week in range(1, FORECAST_WEEKS + 1):

            future_date = last_date + pd.Timedelta(
                weeks=week
            )

            future_row = {
                "Store": store,
                "Holiday_Flag": 0,
                "Temperature": latest["Temperature"],
                "Fuel_Price": latest["Fuel_Price"],
                "CPI": latest["CPI"],
                "Unemployment": latest["Unemployment"],
                "Year": future_date.year,
                "Month": future_date.month,
                "Week": int(future_date.isocalendar().week),
                "Day": future_date.day,
                "Previous_Week_Sales": sales_history[-1],
                "Previous_2_Week_Sales": sales_history[-2],
                "Previous_4_Week_Sales": sales_history[-4]
            }

            future_input = pd.DataFrame(
                [future_row]
            )[FEATURES]

            predicted_sales = model.predict(
                future_input
            )[0]

            future_predictions.append({
                "Store": store,
                "Date": future_date,
                "Predicted_Sales": predicted_sales
            })

            sales_history.append(predicted_sales)

    forecast_df = pd.DataFrame(future_predictions)

    forecast_df.to_csv(
        f"{OUTPUT_DIR}/future_sales_forecast.csv",
        index=False
    )

    # Weekly total forecast graph
    weekly_forecast = forecast_df.groupby(
        "Date"
    )["Predicted_Sales"].sum()

    plt.figure(figsize=(12, 6))
    plt.plot(
        weekly_forecast.index,
        weekly_forecast.values,
        marker="o"
    )

    plt.title("Walmart Next 12 Weeks Sales Forecast")
    plt.xlabel("Future Date")
    plt.ylabel("Predicted Weekly Sales")
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/future_sales_forecast.png"
    )
    plt.close()

    print("Future sales forecast completed!")
    print("Total forecast records:", len(forecast_df))

    return forecast_df


if __name__ == "__main__":
    forecast_future_sales()
