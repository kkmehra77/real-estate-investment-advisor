import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(os.path.join(BASE_DIR, "data", "cleaned_housing.csv"))
small = df.sample(30000, random_state=42)
out_path = os.path.join(BASE_DIR, "data", "app_data.csv")
small.to_csv(out_path, index=False)
print("Saved:", out_path, "| shape:", small.shape)