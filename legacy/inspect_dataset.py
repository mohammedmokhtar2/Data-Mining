import pandas as pd

df = pd.read_csv("data/bbc-text.csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumns:")
print(df.columns)

print("\nCategories:")
print(df["category"].value_counts())