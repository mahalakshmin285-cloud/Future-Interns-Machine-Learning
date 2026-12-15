import pandas as pd

df = pd.read_csv("customer_support_tickets.csv")

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nTicket categories:")
print(df["Ticket Type"].value_counts())

print("\nTicket priorities:")
print(df["Ticket Priority"].value_counts())