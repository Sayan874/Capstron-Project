import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
CSV_PATH = BASE_DIR / "Bengaluru_House_Data.csv"
ARTIFACTS_DIR = BASE_DIR / "server" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def convert_sqft_to_num(value):
    if pd.isna(value):
        return None
    text = str(value).strip()

    # Handle range strings like "2100 - 2850"
    if "-" in text:
        parts = text.split("-")
        if len(parts) == 2:
            try:
                return (float(parts[0].strip()) + float(parts[1].strip())) / 2.0
            except ValueError:
                return None

    # Direct numeric sqft value
    try:
        return float(text)
    except ValueError:
        pass

    # Handle common unit suffixes found in Bengaluru_House_Data.csv
    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z.\s]+?)\s*$", text)
    if not match:
        return None

    num = float(match.group(1))
    unit = match.group(2).lower().replace(".", "").strip()

    unit_to_sqft = {
        "sq meter": 10.7639,
        "sq meters": 10.7639,
        "sq yard": 9.0,
        "sq yards": 9.0,
        "acre": 43560.0,
        "acres": 43560.0,
        "perch": 272.25,
        "guntha": 1089.0,
        "ground": 2400.0,
    }
    factor = unit_to_sqft.get(unit)
    return num * factor if factor is not None else None


def extract_bhk(size_val):
    if pd.isna(size_val):
        return None
    match = re.search(r"(\d+)", str(size_val))
    return int(match.group(1)) if match else None


df = pd.read_csv(CSV_PATH)
df = df.drop(["area_type", "society", "balcony", "availability"], axis="columns", errors="ignore")
df = df.dropna(subset=["location", "size", "total_sqft", "bath", "price"]).copy()

df["bhk"] = df["size"].apply(extract_bhk)
df["total_sqft_num"] = df["total_sqft"].apply(convert_sqft_to_num)
df = df.dropna(subset=["bhk", "total_sqft_num"]).copy()
df = df[(df["bhk"] > 0) & (df["bath"] > 0) & (df["total_sqft_num"] > 0)].copy()

# Filter unrealistic sqft-per-BHK ratios (< 300 sqft per BHK)
df = df[df["total_sqft_num"] / df["bhk"] >= 300].copy()

df["location_clean"] = df["location"].astype(str).str.strip().str.lower()
location_counts = df["location_clean"].value_counts()
rare_locations = location_counts[location_counts <= 10].index
df["location_grouped"] = np.where(df["location_clean"].isin(rare_locations), "other", df["location_clean"])

dummies = pd.get_dummies(df["location_grouped"], drop_first=True, dtype=int)
model_df = pd.concat(
    [
        df[["total_sqft_num", "bath", "bhk"]].rename(columns={"total_sqft_num": "total_sqft"}),
        dummies,
    ],
    axis=1,
)

X = model_df
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
print(f"R^2 score on test set: {model.score(X_test, y_test):.4f}")

columns_payload = {"data_columns": [str(col).strip().lower() for col in X.columns]}
with (ARTIFACTS_DIR / "columns.json").open("w", encoding="utf-8") as f:
    json.dump(columns_payload, f, indent=2)

with (ARTIFACTS_DIR / "banglore_home_prices_model.pickle").open("wb") as f:
    pickle.dump(model, f)

print("Saved columns.json and banglore_home_prices_model.pickle to", ARTIFACTS_DIR)