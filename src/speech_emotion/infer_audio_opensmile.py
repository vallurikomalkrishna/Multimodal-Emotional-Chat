import os
import joblib
import numpy as np
import opensmile
import pandas as pd

# Global label order used by the rest of the project
LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]


class AudioEmotionOpenSmile:
    """
    Uses OpenSMILE eGeMAPS features + RandomForest
    to output an emotion probability vector for a .wav file.
    The returned probabilities are ALWAYS in LABELS order.
    """

    def __init__(self, model_dir: str):
        bundle_path = os.path.join(model_dir, "opensmile_rf.joblib")
        if not os.path.isfile(bundle_path):
            raise FileNotFoundError(f"Model file not found: {bundle_path}")

        bundle = joblib.load(bundle_path)
        self.model = bundle["model"]
        self.feature_cols = bundle["feature_cols"]

        # Same config as training
        self.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )

    def _extract_features(self, audio_path: str) -> np.ndarray:
        feat_df = self.smile.process_file(audio_path)
        feat_series = feat_df.iloc[0]
        feat_dict = feat_series.to_dict()

        # Ensure order and presence of all training columns
        row = {col: feat_dict.get(col, 0.0) for col in self.feature_cols}
        X = pd.DataFrame([row])[self.feature_cols].values
        return X

    def predict_proba(self, audio_path: str) -> np.ndarray:
        """
        Returns probabilities aligned with global LABELS list.
        """
        X = self._extract_features(audio_path)
        proba_raw = self.model.predict_proba(X)[0]  # shape (num_model_classes,)
        class_names = list(self.model.classes_)     # e.g. ['angry', 'calm', ...]

        # Map from model.classes_ order to LABELS order
        out = np.zeros(len(LABELS), dtype=float)
        for i, cls_name in enumerate(class_names):
            if cls_name in LABELS:
                j = LABELS.index(cls_name)
                out[j] = proba_raw[i]
            # if some class not in LABELS, we just ignore it

        # Normalise again (just in case)
        s = out.sum()
        if s > 0:
            out /= s
        return out
