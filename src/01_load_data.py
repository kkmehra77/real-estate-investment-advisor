import pandas as pd

df = pd.read_csv("data/india_housing_prices.csv")

print("Shape (rows, columns):", df.shape)

print(df.head())

print(df.info())

print("Missing values:")
print(df.isnull().sum())

print("Duplicate rows:", df.duplicated().sum())

print(df.describe())