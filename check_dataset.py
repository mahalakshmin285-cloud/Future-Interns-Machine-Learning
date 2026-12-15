
import pandas as pd

# Load the resume dataset
file_path = "dataset/Resume.csv"

df = pd.read_csv(file_path)

print("\n========== RESUME DATASET DETAILS ==========")

# Display dataset size
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display first five records
print("\nFirst 5 Records:")
print(df.head())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

print("\n============================================")
