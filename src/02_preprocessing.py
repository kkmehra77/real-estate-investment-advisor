import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------- 1. Data load ----------
df = pd.read_csv(os.path.join(BASE_DIR, "data", "india_housing_prices.csv"))
print("Shuru mein shape:", df.shape)

# ---------- 2. Duplicates hatao ----------
df = df.drop_duplicates()

# ---------- 3. Missing values bharo ----------
# Numbers wale columns: median se bharo
num_cols = df.select_dtypes(include="number").columns
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())

# Text wale columns: sabse common value (mode) se bharo
cat_cols = df.select_dtypes(include="object").columns
for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode()[0])

# ---------- 4. Naye features banao ----------
# Price per sqft (rupees mein)
df["Price_per_SqFt"] = (df["Price_in_Lakhs"] * 100000) / df["Size_in_SqFt"]

# Property kitni purani hai
df["Age_of_Property"] = 2026 - df["Year_Built"]

# Amenities kitni hain (comma se alag hain)
df["Amenity_Count"] = df["Amenities"].apply(lambda x: len(str(x).split(",")))

# ---------- 5. Target 1: Good_Investment (Classification) ----------
city_median_pps = df.groupby("City")["Price_per_SqFt"].transform("median")
median_age = df["Age_of_Property"].median()

score = (
    (df["Price_per_SqFt"] <= city_median_pps).astype(int)   # city ke median se sasti
    + (df["BHK"] >= 3).astype(int)                           # 3 ya zyada BHK
    + (df["Age_of_Property"] <= median_age).astype(int)      # kam purana
)
df["Good_Investment"] = (score >= 2).astype(int)

# ---------- 6. Target 2: Future_Price_5Y (Regression) ----------
# Har property ka growth rate alag: city, BHK, amenities aur age ke hisaab se
city_rank = df.groupby("City")["Price_per_SqFt"].median().rank(pct=True)   # 0 se 1 tak
city_score = df["City"].map(city_rank)

growth_rate = (
    0.05
    + 0.05 * city_score                  # mehngi city = zyada growth
    + 0.004 * df["BHK"]                  # zyada BHK = thodi zyada growth
    + 0.002 * df["Amenity_Count"]        # zyada amenities = thodi zyada growth
    - 0.0005 * df["Age_of_Property"]     # purani property = thodi kam growth
).clip(0.03, 0.15)                       # 3% se 15% ke beech rakho

df["Growth_Rate"] = growth_rate
df["Future_Price_5Y"] = df["Price_in_Lakhs"] * (1 + growth_rate) ** 5

# ---------- 7. Save ----------
print("Cleaning ke baad shape:", df.shape)
print(df["Good_Investment"].value_counts())
print(df[["Price_in_Lakhs", "Future_Price_5Y", "Good_Investment"]].head())

out_path = os.path.join(BASE_DIR, "data", "cleaned_housing.csv")
df.to_csv(out_path, index=False)
print("Saved:", out_path)