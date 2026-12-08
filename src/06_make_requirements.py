import os
from importlib.metadata import version

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

packages = ["pandas", "numpy", "scikit-learn", "xgboost",
            "streamlit", "matplotlib", "seaborn", "joblib"]

lines = [f"{p}=={version(p)}" for p in packages]
with open(os.path.join(BASE_DIR, "requirements.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))