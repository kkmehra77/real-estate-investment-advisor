import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(os.path.join(BASE_DIR, "data", "india_housing_prices.csv"))
print("Shuru mein shape:", df.shape)

df = df.drop_duplicates()

num_cols = df.select_dtypes(include="number").columns
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())

cat_cols = df.select_dtypes(include="object").columns
for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode()[0])

df["Price_per_SqFt"] = (df["Price_in_Lakhs"] * 100000) / df["Size_in_SqFt"]

df["Age_of_Property"] = 2026 - df["Year_Built"]

df["Amenity_Count"] = df["Amenities"].apply(lambda x: len(str(x).split(",")))

city_median_pps = df.groupby("City")["Price_per_SqFt"].transform("median")
median_age = df["Age_of_Property"].median()

score = (
    (df["Price_per_SqFt"] <= city_median_pps).astype(int)
    + (df["BHK"] >= 3).astype(int)
    + (df["Age_of_Property"] <= median_age).astype(int)
)
df["Good_Investment"] = (score >= 2).astype(int)

city_rank = df.groupby("City")["Price_per_SqFt"].median().rank(pct=True)
city_score = df["City"].map(city_rank)

growth_rate = (
    0.05
    + 0.05 * city_score
    + 0.004 * df["BHK"]
    + 0.002 * df["Amenity_Count"]
    - 0.0005 * df["Age_of_Property"]
).clip(0.03, 0.15)

df["Growth_Rate"] = growth_rate
df["Future_Price_5Y"] = df["Price_in_Lakhs"] * (1 + growth_rate) ** 5

print("Cleaning ke baad shape:", df.shape)
print(df["Good_Investment"].value_counts())
print(df[["Price_in_Lakhs", "Future_Price_5Y", "Good_Investment"]].head())

out_path = os.path.join(BASE_DIR, "data", "cleaned_housing.csv")
df.to_csv(out_path, index=False)
print("Saved:", out_path)