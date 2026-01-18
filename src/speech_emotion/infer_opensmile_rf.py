# src/speech_emotion/infer_opensmile_rf.py
import os
import joblib
import numpy as np
import pandas as pd


class OpenSmileRFEmotion:
    """
    Inference wrapper for OpenSMILE + RandomForest bundle saved as:
      models/speech_emotion/opensmile_rf_actor_split/opensmile_rf_actor_split.joblib

    This version does NOT recompute OpenSMILE features at runtime.
    It looks up the audio filename inside the feature CSV (ravdess_opensmile_eGeMAPS.csv),
    then runs model.predict_proba(features).
    """

    def __init__(self, model_dir: str):
        self.model_dir = model_dir

        # Find a *.joblib inside the folder (robust)
        joblibs = [f for f in os.listdir(model_dir) if f.endswith(".joblib")]
        if not joblibs:
            raise FileNotFoundError(f"No .joblib bundle found in: {model_dir}")

        self.bundle_path = os.path.join(model_dir, joblibs[0])
        self.bundle = joblib.load(self.bundle_path)

        if "model" not in self.bundle:
            raise ValueError("Bundle missing key 'model'")
        self.model = self.bundle["model"]

        self.feature_columns = self.bundle.get("feature_columns", None)
        self.labels = self.bundle.get("labels", None)
        self.feature_csv = self.bundle.get("feature_csv", None)

        if self.feature_csv is None or not os.path.exists(self.feature_csv):
            raise FileNotFoundError(
                f"feature_csv missing or not found in bundle.\n"
                f"Bundle feature_csv: {self.feature_csv}"
            )

        # Cache the CSV once (fast inference)
        self.df_feat = pd.read_csv(self.feature_csv)

        # Required columns in feature csv
        if "filename" not in self.df_feat.columns:
            raise ValueError("Feature CSV must contain a 'filename' column.")
        if self.feature_columns is None:
            # If not saved, infer from CSV columns
            drop_cols = {"label", "filename", "actor_id", "wav_path"}
            self.feature_columns = [c for c in self.df_feat.columns if c not in drop_cols]

        if self.labels is None:
            # Fallback label order
            self.labels = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

        # Make a quick lookup dict: filename -> row index (if duplicates exist, first wins)
        self._index = {}
        for idx, fn in enumerate(self.df_feat["filename"].astype(str).tolist()):
            if fn not in self._index:
                self._index[fn] = idx

    def predict_proba(self, audio_path: str) -> np.ndarray:
        fn = os.path.basename(audio_path)

        if fn not in self._index:
            raise FileNotFoundError(
                f"OpenSMILE features not found for filename: {fn}\n"
                f"Make sure this file exists in: {self.feature_csv}"
            )

        row = self.df_feat.iloc[self._index[fn]]
        x = row[self.feature_columns].astype(np.float32).values.reshape(1, -1)

        # sklearn predict_proba returns probs aligned to model.classes_
        probs = self.model.predict_proba(x)[0]

        # Ensure probs are aligned to LABELS order
        # model.classes_ are the label names used during training
        cls = list(self.model.classes_)
        out = np.zeros(len(self.labels), dtype=np.float32)

        for i, lab in enumerate(self.labels):
            if lab in cls:
                out[i] = probs[cls.index(lab)]
            else:
                out[i] = 0.0

        # normalize safe
        out = out / (out.sum() + 1e-9)
        return out

    def predict_label(self, audio_path: str) -> str:
        p = self.predict_proba(audio_path)
        return self.labels[int(np.argmax(p))]
