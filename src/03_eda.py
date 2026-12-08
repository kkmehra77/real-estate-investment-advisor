import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # charts popup nahi honge, seedhe file mein save honge
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- Setup ----------
# Project folder ka rasta khud nikaal lo (src ke ek level upar)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(os.path.join(BASE_DIR, "data", "cleaned_housing.csv"))

EDA_DIR = os.path.join(BASE_DIR, "outputs", "eda")
os.makedirs(EDA_DIR, exist_ok=True)   # charts ke liye folder

def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, f"{name}.png"))
    plt.close()

# ================= 1-5: Price & Size =================
# Q1: Price ka distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Price_in_Lakhs"], bins=50)
plt.title("Q1: Distribution of Property Prices (Lakhs)")
save("q01_price_distribution")

# Q2: Size ka distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Size_in_SqFt"], bins=50)
plt.title("Q2: Distribution of Property Sizes (SqFt)")
save("q02_size_distribution")

# Q3: Property type ke hisaab se price per sqft
plt.figure(figsize=(8, 5))
sns.boxplot(x="Property_Type", y="Price_per_SqFt", data=df)
plt.title("Q3: Price per SqFt by Property Type")
save("q03_pps_by_property_type")

# Q4: Size vs Price (5000 random points, warna chart bhari ho jayega)
plt.figure(figsize=(8, 5))
sample = df.sample(5000, random_state=42)
sns.scatterplot(x="Size_in_SqFt", y="Price_in_Lakhs", data=sample, alpha=0.4)
plt.title("Q4: Size vs Price")
save("q04_size_vs_price")
print("Q4 correlation (Size vs Price):", df["Size_in_SqFt"].corr(df["Price_in_Lakhs"]))

# Q5: Outliers (boxplot + IQR method se count)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(y=df["Price_per_SqFt"], ax=axes[0]); axes[0].set_title("Price per SqFt")
sns.boxplot(y=df["Size_in_SqFt"], ax=axes[1]);   axes[1].set_title("Size in SqFt")
plt.suptitle("Q5: Outliers")
save("q05_outliers")

for col in ["Price_per_SqFt", "Size_in_SqFt"]:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    outliers = df[(df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)]
    print(f"Q5 {col}: {len(outliers)} outliers")

# ================= 6-10: Location =================
# Q6: State wise average price per sqft
plt.figure(figsize=(10, 5))
df.groupby("State")["Price_per_SqFt"].mean().sort_values().plot(kind="bar")
plt.title("Q6: Avg Price per SqFt by State")
save("q06_pps_by_state")

# Q7: City wise average price
plt.figure(figsize=(10, 5))
df.groupby("City")["Price_in_Lakhs"].mean().sort_values().plot(kind="bar")
plt.title("Q7: Avg Price (Lakhs) by City")
save("q07_price_by_city")

# Q8: Locality wise median age (top 15 sabse purani localities)
age_by_locality = df.groupby("Locality")["Age_of_Property"].median().sort_values(ascending=False)
print("Q8 Median age by locality (top 15):")
print(age_by_locality.head(15))
plt.figure(figsize=(10, 5))
age_by_locality.head(15).plot(kind="bar")
plt.title("Q8: Median Age of Property by Locality (Top 15)")
save("q08_median_age_locality")

# Q9: BHK distribution across cities
pd.crosstab(df["City"], df["BHK"]).plot(kind="bar", stacked=True, figsize=(12, 6))
plt.title("Q9: BHK Distribution across Cities")
save("q09_bhk_by_city")

# Q10: Top 5 mehngi localities ka price trend (Year_Built ke saath)
top5 = df.groupby("Locality")["Price_in_Lakhs"].mean().nlargest(5).index
print("Q10 Top 5 expensive localities:", list(top5))
trend = (df[df["Locality"].isin(top5)]
         .groupby(["Year_Built", "Locality"])["Price_in_Lakhs"].mean().unstack())
trend.plot(figsize=(10, 5))
plt.title("Q10: Price Trend - Top 5 Expensive Localities")
save("q10_top5_locality_trend")

# ================= 11-15: Correlation =================
# Q11: Numeric columns ka correlation heatmap
plt.figure(figsize=(12, 9))
corr = df.drop(columns=["ID"]).select_dtypes(include="number").corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Q11: Correlation Heatmap")
save("q11_correlation_heatmap")

# Q12: Nearby Schools vs Price per SqFt
plt.figure(figsize=(8, 5))
df.groupby("Nearby_Schools")["Price_per_SqFt"].mean().plot(marker="o")
plt.title("Q12: Nearby Schools vs Avg Price per SqFt")
save("q12_schools_vs_pps")

# Q13: Nearby Hospitals vs Price per SqFt
plt.figure(figsize=(8, 5))
df.groupby("Nearby_Hospitals")["Price_per_SqFt"].mean().plot(marker="o")
plt.title("Q13: Nearby Hospitals vs Avg Price per SqFt")
save("q13_hospitals_vs_pps")

# Q14: Furnished status vs Price
plt.figure(figsize=(8, 5))
df.groupby("Furnished_Status")["Price_in_Lakhs"].mean().plot(kind="bar")
plt.title("Q14: Avg Price by Furnished Status")
save("q14_price_by_furnished")

# Q15: Facing direction vs Price per SqFt
plt.figure(figsize=(8, 5))
df.groupby("Facing")["Price_per_SqFt"].mean().plot(kind="bar")
plt.title("Q15: Avg Price per SqFt by Facing")
save("q15_pps_by_facing")

# ================= 16-20: Ownership / Amenities / Transport =================
# Q16: Owner type count
plt.figure(figsize=(8, 5))
df["Owner_Type"].value_counts().plot(kind="bar")
plt.title("Q16: Properties by Owner Type")
save("q16_owner_type")

# Q17: Availability status count
plt.figure(figsize=(8, 5))
df["Availability_Status"].value_counts().plot(kind="bar")
plt.title("Q17: Properties by Availability Status")
save("q17_availability_status")

# Q18: Parking space vs Price
plt.figure(figsize=(8, 5))
df.groupby("Parking_Space")["Price_in_Lakhs"].mean().plot(kind="bar")
plt.title("Q18: Avg Price by Parking Space")
save("q18_parking_vs_price")

# Q19: Amenity count vs Price per SqFt
plt.figure(figsize=(8, 5))
df.groupby("Amenity_Count")["Price_per_SqFt"].mean().plot(marker="o")
plt.title("Q19: Amenity Count vs Avg Price per SqFt")
save("q19_amenities_vs_pps")

# Q20: Public transport vs Price per SqFt aur Good Investment
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
df.groupby("Public_Transport_Accessibility")["Price_per_SqFt"].mean().plot(kind="bar", ax=axes[0])
axes[0].set_title("Avg Price per SqFt")
df.groupby("Public_Transport_Accessibility")["Good_Investment"].mean().plot(kind="bar", ax=axes[1])
axes[1].set_title("Share of Good Investments")
plt.suptitle("Q20: Public Transport Accessibility")
save("q20_transport")

print("\nEDA complete! Charts yahan save hue hain:", EDA_DIR)