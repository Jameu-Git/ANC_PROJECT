"""
classifier_runtime.py
---------------------
Runtime wrapper for the frozen Phase 5 noise-type classifier
(HGBC, C=1.0s context window, H=100ms hop, 16 kHz audio).

Loads configuration, SHA-256 checksum, feature order, class mapping, and
optimal FxLMS step-size (mu) lookup table from models/final/classifier_config.json.
"""

import os
import json
import hashlib
import joblib
import numpy as np

from extract_window_features import (
    compute_window_feature,
    SR as EXTRACT_SR,
    N_MFCC as EXTRACT_N_MFCC,
    N_FFT as EXTRACT_N_FFT,
    HOP_LEN as EXTRACT_HOP_LEN,
)


class FrozenClassifier:
    """Validated runtime wrapper around the frozen HGBC C=1.0s classifier."""

    def __init__(
        self,
        config_path=os.path.join("models", "final", "classifier_config.json"),
        feature_columns_path=os.path.join("models", "windowed", "feature_columns.json"),
    ):
        self.config_path = os.path.abspath(config_path)
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Classifier config not found: {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        config_dir = os.path.dirname(self.config_path)
        project_root = os.path.dirname(os.path.dirname(config_dir))

        # 1. Resolve and verify model file SHA-256
        self.model_path = os.path.join(config_dir, self.config["model_file"])
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        with open(self.model_path, "rb") as f:
            actual_sha = hashlib.sha256(f.read()).hexdigest()
        expected_sha = self.config["model_sha256"]
        if actual_sha != expected_sha:
            raise ValueError(
                f"Model SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )

        self.model = joblib.load(self.model_path)

        # 2. Validate feature order against config and feature_columns.json
        self.feature_columns = list(self.config["feature_columns"])
        if len(self.feature_columns) != self.model.n_features_in_:
            raise ValueError(
                f"Feature count mismatch: config has {len(self.feature_columns)}, "
                f"model expects {self.model.n_features_in_}"
            )

        if feature_columns_path is not None:
            fc_path = (
                feature_columns_path
                if os.path.isabs(feature_columns_path) or os.path.exists(feature_columns_path)
                else os.path.join(project_root, feature_columns_path)
            )
            if not os.path.exists(fc_path):
                raise FileNotFoundError(f"feature_columns.json not found: {fc_path}")
            with open(fc_path, "r", encoding="utf-8") as f:
                fc_data = json.load(f)
            expected_cols = fc_data["windowed_models"]["columns"]
            if self.feature_columns != expected_cols:
                raise ValueError(
                    "Feature column order mismatch between classifier_config.json "
                    "and feature_columns.json['windowed_models']['columns']! "
                    f"Config starts with {self.feature_columns[:4]}, "
                    f"expected {expected_cols[:4]}."
                )

        # 3. Validate extraction parameters match extract_window_features.py
        self.sample_rate = int(self.config["sample_rate"])
        self.window_samples = int(self.config["window_samples"])
        mfcc_cfg = self.config["mfcc_settings"]
        if (
            self.sample_rate != EXTRACT_SR
            or int(mfcc_cfg["n_mfcc"]) != EXTRACT_N_MFCC
            or int(mfcc_cfg["n_fft"]) != EXTRACT_N_FFT
            or int(mfcc_cfg["hop_length"]) != EXTRACT_HOP_LEN
        ):
            raise ValueError(
                "MFCC settings in classifier_config.json do not match "
                "extract_window_features.py constants."
            )

        # 4. Validate class order against model.classes_ and mu lookup table
        self.class_order = list(self.config["class_order"])
        model_classes = list(self.model.classes_)
        if model_classes != list(range(len(self.class_order))):
            raise ValueError(
                f"Unexpected model.classes_: {model_classes} for class_order {self.class_order}"
            )
        if self.class_order != sorted(self.class_order):
            raise ValueError(
                f"class_order must be sorted to match LabelEncoder alphabetical mapping: {self.class_order}"
            )

        mu_rel = self.config["mu_lookup_table"]
        mu_path = mu_rel if os.path.isabs(mu_rel) or os.path.exists(mu_rel) else os.path.join(project_root, mu_rel)
        if not os.path.exists(mu_path):
            raise FileNotFoundError(f"mu lookup table not found: {mu_path}")
        with open(mu_path, "r", encoding="utf-8") as f:
            self.mu_table = json.load(f)

        if set(self.class_order) != set(self.mu_table.keys()):
            raise ValueError(
                f"Class names mismatch between classifier_config.json ({self.class_order}) "
                f"and mu lookup table ({sorted(self.mu_table.keys())})"
            )

    def extract_features(self, window):
        """Validate 1-D float audio slice and compute 80-dim feature vector in config order."""
        arr = np.asarray(window)
        if arr.ndim != 1:
            raise ValueError(
                f"Expected 1-D audio array of length {self.window_samples}, got shape {arr.shape}"
            )
        if arr.shape[0] != self.window_samples:
            raise ValueError(
                f"Expected window of exactly {self.window_samples} samples "
                f"({self.sample_rate} Hz * {self.config['context_s']} s), got {arr.shape[0]}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            raise ValueError(f"Expected floating-point audio array, got dtype {arr.dtype}")
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError("Input audio window contains NaN or Inf values")

        raw_vec = compute_window_feature(arr)
        n_mfcc = int(self.config["mfcc_settings"]["n_mfcc"])
        feat_map = {}
        for i in range(n_mfcc):
            feat_map[f"mfcc_mean_{i}"] = float(raw_vec[i])
            feat_map[f"mfcc_std_{i}"] = float(raw_vec[n_mfcc + i])

        X = np.array([[feat_map[col] for col in self.feature_columns]], dtype=np.float64)
        if np.isnan(X).any() or np.isinf(X).any():
            raise ValueError("Computed MFCC feature vector contains NaN or Inf values")
        return X

    def predict_proba(self, window):
        """
        Compute class probabilities and argmax class for a 1.0 s audio slice at 16 kHz.

        Returns:
            (prob_dict, predicted_class): ({class_name: probability}, str)
        """
        X = self.extract_features(window)
        probs = self.model.predict_proba(X)[0]
        prob_dict = {
            cls_name: float(probs[idx])
            for idx, cls_name in enumerate(self.class_order)
        }
        pred_class = self.class_order[int(np.argmax(probs))]
        return prob_dict, pred_class

    def mu_for(self, class_name):
        """Return the optimal FxLMS step-size (mu) for a predicted noise class."""
        if class_name not in self.mu_table:
            raise KeyError(
                f"Unknown class '{class_name}'. Valid classes: {self.class_order}"
            )
        return float(self.mu_table[class_name]["optimal_mu"])
