import json
import joblib
import numpy as np
import pandas as pd

csv_cols = [c for c in pd.read_csv("features/windowed_C1.0_H100.csv", nrows=1).columns
            if c.startswith("mfcc_")]
means_first = ([f"mfcc_mean_{i}" for i in range(40)]
               + [f"mfcc_std_{i}" for i in range(40)])
assert sorted(csv_cols) == sorted(means_first), "unexpected feature columns"

old = joblib.load("models/classifier.pkl")
old_order = list(old.feature_names_in_)
print("old model order == windowed CSV file order:", old_order == csv_cols)
print("old model order == means-first order      :", old_order == means_first)

# Empirical check: which order do the NEW models expect?
m = joblib.load("models/windowed/RF_C2.0_H100.joblib")
w = pd.read_csv("features/windowed_C2.0_H100.csv")
t = w[w["fold"].isin([9, 10])]
y = t["class"].values
classes = sorted(w["class"].unique())
for name, cols in [("means-first", means_first), ("interleaved", old_order)]:
    p = m.predict(t[cols].values)
    if np.asarray(p).dtype.kind in "iu":
        p = [classes[i] for i in p]
    print(f"RF_C2.0 test accuracy, {name} order: {(np.array(p) == y).mean():.4f}")

out = {
    "old_clip_model": {
        "file": "models/classifier.pkl",
        "pass_as": "pandas DataFrame with these column names",
        "columns": old_order,
    },
    "windowed_models": {
        "folder": "models/windowed",
        "pass_as": "numpy array with columns in this order (models were fitted without names)",
        "columns": means_first,
    },
}
with open("models/windowed/feature_columns.json", "w") as f:
    json.dump(out, f, indent=2)
print("wrote models/windowed/feature_columns.json")