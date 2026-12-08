import pandas as pd

# CSV file padh rahe hain
df = pd.read_csv("data/india_housing_prices.csv")

# Kitni rows aur columns hain
print("Shape (rows, columns):", df.shape)

# Pehli 5 rows
print(df.head())

# Columns ke naam aur data type
print(df.info())

# Har column mein kitni values missing hain
print("Missing values:")
print(df.isnull().sum())

# Kitni rows duplicate hain
print("Duplicate rows:", df.duplicated().sum())

# Numbers ka summary (min, max, average)
print(df.describe())