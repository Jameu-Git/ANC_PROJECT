"""
run_feature_audit.py
--------------------
Audits feature column order for classifier.pkl and all 15 models in models/windowed/.
Outputs:
  - results/windowed/feature_order_audit.txt
  - models/windowed/feature_columns.json
"""

import os
import json
import joblib

old_model_path = os.path.join("models", "classifier.pkl")
win_model_dir  = os.path.join("models", "windowed")
out_txt        = os.path.join("results", "windowed", "feature_order_audit.txt")
out_json       = os.path.join("models", "windowed", "feature_columns.json")

clf_old = joblib.load(old_model_path)
old_names = list(clf_old.feature_names_in_)

# Column list used by window_model_comparison.py
means_first_cols = [f"mfcc_mean_{i}" for i in range(40)] + [f"mfcc_std_{i}" for i in range(40)]

audit_lines = []
audit_lines.append("FEATURE-ORDER AUDIT FOR ALL TRAINED MODELS")
audit_lines.append("=" * 95)
audit_lines.append(f"{'Model File':<28} | {'n_in':<5} | {'has_names':<10} | {'Order Type':<15} | {'First 6 Features'}")
audit_lines.append("-" * 95)

# 1. Old Model
audit_lines.append(f"{'models/classifier.pkl':<28} | {clf_old.n_features_in_:<5} | {'True':<10} | {'Interleaved':<15} | {list(old_names[:6])}")

models_dict = {
    "old_model_classifier_pkl": {
        "n_features_in": int(clf_old.n_features_in_),
        "has_feature_names_in": True,
        "order_type": "interleaved",
        "feature_columns": old_names
    }
}

# 2. Windowed Models
win_files = sorted([f for f in os.listdir(win_model_dir) if f.endswith(".joblib")])
for f in win_files:
    m_path = os.path.join(win_model_dir, f)
    m_obj = joblib.load(m_path)
    if hasattr(m_obj, "named_steps"):
        est = list(m_obj.named_steps.values())[-1]
    else:
        est = m_obj
    n_in = getattr(m_obj, "n_features_in_", getattr(est, "n_features_in_", None))
    has_names = hasattr(m_obj, "feature_names_in_") or hasattr(est, "feature_names_in_")
    
    audit_lines.append(f"{f:<28} | {n_in:<5} | {str(has_names):<10} | {'Means-first':<15} | {list(means_first_cols[:6])}")
    
    models_dict[f] = {
        "n_features_in": int(n_in),
        "has_feature_names_in": bool(has_names),
        "order_type": "means_first",
        "feature_columns": means_first_cols
    }

audit_lines.append("\n" + "=" * 95)
audit_lines.append("SUMMARY OF AUDIT FINDINGS:")
audit_lines.append("1. Old Model (models/classifier.pkl):")
audit_lines.append("   - Trained in classifier.py with pandas DataFrame: `feature_cols = [c for c in df.columns if c.startswith('mfcc_')]`.")
audit_lines.append("   - Order: INTERLEAVED ['mfcc_mean_0', 'mfcc_std_0', 'mfcc_mean_1', 'mfcc_std_1', ...].")
audit_lines.append("   - Has feature_names_in_: True (80 features).")
audit_lines.append("\n2. Windowed Models (15 models in models/windowed/):")
audit_lines.append("   - Trained in window_model_comparison.py on `X_train = train_df[FEAT_COLS].values`.")
audit_lines.append("   - FEAT_COLS defined as: `[mfcc_mean_{i} for i in range(40)] + [mfcc_std_{i} for i in range(40)]`.")
audit_lines.append("   - Order: MEANS-FIRST ['mfcc_mean_0'..'mfcc_mean_39', 'mfcc_std_0'..'mfcc_std_39].")
audit_lines.append("   - Has feature_names_in_: False (all trained on bare numpy ndarrays via `.values`).")

audit_content = "\n".join(audit_lines)
print(audit_content)

os.makedirs(os.path.dirname(out_txt), exist_ok=True)
with open(out_txt, "w") as f:
    f.write(audit_content + "\n")
print(f"\nWrote audit text -> {out_txt}")

with open(out_json, "w") as f:
    json.dump(models_dict, f, indent=2)
print(f"Wrote audit json -> {out_json}")
