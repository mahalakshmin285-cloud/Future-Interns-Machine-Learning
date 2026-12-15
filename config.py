
import os

DATA_FILE = "Walmart.csv"
OUTPUT_DIR = "outputs"

FORECAST_WEEKS = 12

FEATURES = [
    "Store",
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "Year",
    "Month",
    "Week",
    "Day",
    "Previous_Week_Sales",
    "Previous_2_Week_Sales",
    "Previous_4_Week_Sales"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
