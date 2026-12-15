
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Dataset
DATASET_PATH = BASE_DIR / "customer_support_tickets.csv"

# Output folder
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Output files
CLEANED_DATA_PATH = OUTPUT_DIR / "cleaned_tickets.csv"

CATEGORY_MODEL_PATH = OUTPUT_DIR / "category_model.pkl"
PRIORITY_MODEL_PATH = OUTPUT_DIR / "priority_model.pkl"

CATEGORY_METRICS_PATH = OUTPUT_DIR / "category_metrics.csv"
PRIORITY_METRICS_PATH = OUTPUT_DIR / "priority_metrics.csv"

# Dataset columns
TEXT_COLUMNS = ["Ticket Subject", "Ticket Description"]
CATEGORY_COLUMN = "Ticket Type"
PRIORITY_COLUMN = "Ticket Priority"
