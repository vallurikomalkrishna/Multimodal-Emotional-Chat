import os
import joblib
import numpy as np
import pandas as pd

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

class OpenSmileRFACTOR:
    """
    Inference for OpenSMILE eGeMAPS + RandomForest (actor-wise split model).
    Uses the precomputed feature CSV and matches rows by filename.
    """
    def __init__(self, bundle_path: str):
        if not os.path.exists(bundle_path):
            raise FileNotFoundError(f"RF bundle not found: {bundle_path}")

        self.bundle_path = bundle_path
        bundle = joblib.load(bundle_path)

        self.pipe = bundle["model"]  # pipeline: scaler + kbest + rf
        self.feature_cols = bundle["feature_columns"]
        self.labels = bundle.get("labels", LABELS)
        self.feature_csv = bundle["feature_csv"]

        if not os.path.exists(self.feature_csv):
            raise FileNotFoundError(f"Feature CSV missing: {self.feature_csv}")

        # load once
        self.df_feat = pd.read_csv(self.feature_csv)
        if "filename" not in self.df_feat.columns:
            raise ValueError("Feature CSV must contain 'filename' column.")
        self.df_feat["filename"] = self.df_feat["filename"].astype(str)

    def predict_proba(self, audio_path: str) -> np.ndarray:
        fn = os.path.basename(audio_path)

        row = self.df_feat[self.df_feat["filename"] == fn]
        if len(row) == 0:
            raise ValueError(
                f"Filename not found in feature CSV: {fn}\n"
                f"Make sure {fn} exists inside {self.feature_csv}"
            )

        # Use first match (should be unique)
        x = row[self.feature_cols].astype(np.float32).values[0].reshape(1, -1)
        p = self.pipe.predict_proba(x)[0].astype(np.float32)

        # Ensure length = 8
        if len(p) != len(self.labels):
            raise ValueError(f"Expected {len(self.labels)} probs, got {len(p)}")

        # normalize (safety)
        p = p / (p.sum() + 1e-9)
        return p

    def predict(self, audio_path: str) -> str:
        p = self.predict_proba(audio_path)
        return self.labels[int(np.argmax(p))]
