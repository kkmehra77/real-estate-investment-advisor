import os
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay,
                             mean_squared_error, mean_absolute_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# ================= Setup =================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data bahut bada hai, isliye 50,000 rows se train karenge (tez chalega).
# Poora data chahiye toh None likh do (par time zyada lagega).
SAMPLE_SIZE = 50000

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "outputs", "model_results")
ART_DIR = os.path.join(BASE_DIR, "mlartifacts")
DB_PATH = os.path.join(BASE_DIR, "mlflow.db").replace("\\", "/")
for folder in [MODEL_DIR, RESULT_DIR, ART_DIR]:
    os.makedirs(folder, exist_ok=True)

# MLflow ka data is project folder mein hi save hoga
mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")

def use_experiment(name):
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=Path(ART_DIR).as_uri())
    mlflow.set_experiment(name)

# ================= Data load =================
df = pd.read_csv(os.path.join(BASE_DIR, "data", "cleaned_housing.csv"))
if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
    df = df.sample(SAMPLE_SIZE, random_state=42)
print("Data shape:", df.shape)

# ================= Features (X) aur Target (y) =================
drop_always = ["ID", "Locality", "Amenities", "Growth_Rate"]

# Classification: Price_per_SqFt hataya (label ka rule isi se bana hai)
Xc = df.drop(columns=drop_always + ["Price_per_SqFt", "Future_Price_5Y", "Good_Investment"])
yc = df["Good_Investment"]

# Regression: current price ab input mein hai, forecast ke liye zaroori
Xr = df.drop(columns=drop_always + ["Price_per_SqFt",
                                    "Good_Investment", "Future_Price_5Y"])
yr = df["Future_Price_5Y"]

# Train / Test split (80% / 20%)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    Xc, yc, test_size=0.2, random_state=42, stratify=yc)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    Xr, yr, test_size=0.2, random_state=42)

# ================= Preprocessing (scaling + encoding) =================
def make_preprocessor(X):
    cat_cols = X.select_dtypes(include="object").columns.tolist()    # text columns
    num_cols = X.select_dtypes(exclude="object").columns.tolist()    # number columns
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),                          # scaling
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),    # encoding
    ])

# ================= CLASSIFICATION (5 models) =================
classifiers = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "DecisionTree": DecisionTreeClassifier(max_depth=10, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=12,
                                           n_jobs=-1, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                             n_jobs=-1, random_state=42),
}

use_experiment("Good_Investment_Classification")
cls_rows, best_cls = [], {"f1": -1}

for name, model in classifiers.items():
    print(f"\n[Classification] Training: {name} ...")
    pipe = Pipeline([("prep", make_preprocessor(Xc)), ("model", model)])

    with mlflow.start_run(run_name=name) as run:
        pipe.fit(Xc_train, yc_train)
        pred = pipe.predict(Xc_test)
        proba = pipe.predict_proba(Xc_test)[:, 1]

        m = {
            "accuracy": accuracy_score(yc_test, pred),
            "precision": precision_score(yc_test, pred),
            "recall": recall_score(yc_test, pred),
            "f1": f1_score(yc_test, pred),
            "roc_auc": roc_auc_score(yc_test, proba),
        }

        # MLflow mein save: params, metrics, confusion matrix, model
        mlflow.log_param("model_name", name)
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(m)

        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_predictions(yc_test, pred, ax=ax)
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        mlflow.sklearn.log_model(pipe, "model", serialization_format="cloudpickle")

        cls_rows.append({"model": name, **m})
        print({k: round(v, 4) for k, v in m.items()})

        if m["f1"] > best_cls["f1"]:
            best_cls = {"f1": m["f1"], "name": name, "pipe": pipe, "run_id": run.info.run_id}

cls_df = pd.DataFrame(cls_rows).sort_values("f1", ascending=False)
print("\n===== CLASSIFICATION RESULTS =====")
print(cls_df.round(4).to_string(index=False))
cls_df.to_csv(os.path.join(RESULT_DIR, "classification_results.csv"), index=False)

joblib.dump({"model": best_cls["pipe"], "features": list(Xc.columns), "name": best_cls["name"]},
            os.path.join(MODEL_DIR, "best_classifier.joblib"), compress=3)
print("Best classifier:", best_cls["name"])

try:
    mlflow.register_model(f"runs:/{best_cls['run_id']}/model", "RealEstate_Classifier")
    print("Registry mein register hua: RealEstate_Classifier")
except Exception as e:
    print("Registry warning:", e)

# ================= REGRESSION (5 models) =================
regressors = {
    "LinearRegression": LinearRegression(),
    "DecisionTree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=12,
                                          n_jobs=-1, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                            n_jobs=-1, random_state=42),
}

use_experiment("Future_Price_Regression")
reg_rows, best_reg = [], {"rmse": float("inf")}

for name, model in regressors.items():
    print(f"\n[Regression] Training: {name} ...")
    pipe = Pipeline([("prep", make_preprocessor(Xr)), ("model", model)])

    with mlflow.start_run(run_name=name) as run:
        pipe.fit(Xr_train, yr_train)
        pred = pipe.predict(Xr_test)

        mse = mean_squared_error(yr_test, pred)
        m = {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": mean_absolute_error(yr_test, pred),
            "r2": r2_score(yr_test, pred),
        }

        mlflow.log_param("model_name", name)
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(m)
        mlflow.sklearn.log_model(pipe, "model", serialization_format="cloudpickle")

        reg_rows.append({"model": name, **m})
        print({k: round(v, 4) for k, v in m.items()})

        if m["rmse"] < best_reg["rmse"]:
            best_reg = {"rmse": m["rmse"], "name": name, "pipe": pipe, "run_id": run.info.run_id}

reg_df = pd.DataFrame(reg_rows).sort_values("rmse")
print("\n===== REGRESSION RESULTS =====")
print(reg_df.round(4).to_string(index=False))
reg_df.to_csv(os.path.join(RESULT_DIR, "regression_results.csv"), index=False)

joblib.dump({"model": best_reg["pipe"], "features": list(Xr.columns), "name": best_reg["name"]},
            os.path.join(MODEL_DIR, "best_regressor.joblib"), compress=3)
print("Best regressor:", best_reg["name"])

try:
    mlflow.register_model(f"runs:/{best_reg['run_id']}/model", "RealEstate_Regressor")
    print("Registry mein register hua: RealEstate_Regressor")
except Exception as e:
    print("Registry warning:", e)

print("\nTraining complete!")