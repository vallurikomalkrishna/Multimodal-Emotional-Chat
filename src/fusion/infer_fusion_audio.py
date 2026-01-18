import os
import numpy as np
import pandas as pd
import joblib

from src.speech_emotion.infer_audio1 import AudioEmotionWavLM, LABELS


FUSION_BUNDLE_PATH = os.path.join(
    "models", "speech_emotion", "fusion_wavlm_opensmile_actor_split", "fusion_alpha.joblib"
)

OPENSML_BUNDLE_PATH = os.path.join(
    "models", "speech_emotion", "opensmile_xgb_actor_split_18_20", "opensmile_xgb_actor_split_18_20.joblib"
)

FEATURE_CSV = os.path.join("data", "ravdess", "ravdess_opensmile_eGeMAPS.csv")
WAVLM_DIR = os.path.join("models", "speech_emotion", "wavlm")


def normalize(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p / (p.sum() + 1e-9)


class AudioEmotionFusionInfer:
    """
    Inference using saved fusion alpha:
      p_final = alpha * p_wavlm + (1-alpha) * p_opensmile

    NOTE: OpenSMILE probs are computed via the saved pipeline using features
    looked up from FEATURE_CSV (works for dataset audio with matching filenames).
    """

    def __init__(self):
        if not os.path.exists(FUSION_BUNDLE_PATH):
            raise FileNotFoundError(f"Fusion bundle not found: {FUSION_BUNDLE_PATH}")
        if not os.path.exists(OPENSML_BUNDLE_PATH):
            raise FileNotFoundError(f"OpenSMILE bundle not found: {OPENSML_BUNDLE_PATH}")
        if not os.path.exists(FEATURE_CSV):
            raise FileNotFoundError(f"Feature CSV not found: {FEATURE_CSV}")
        if not os.path.exists(WAVLM_DIR):
            raise FileNotFoundError(f"WavLM model dir not found: {WAVLM_DIR}")

        fusion_bundle = joblib.load(FUSION_BUNDLE_PATH)
        self.alpha = float(fusion_bundle["alpha"])

        os_bundle = joblib.load(OPENSML_BUNDLE_PATH)
        self.opensmile_pipe = os_bundle["model"]
        self.feat_cols = os_bundle["feature_columns"]

        self.df_feat = pd.read_csv(FEATURE_CSV)
        if "filename" not in self.df_feat.columns:
            raise ValueError("FEATURE_CSV must contain a 'filename' column.")

        self.df_feat["__base__"] = self.df_feat["filename"].astype(str).apply(os.path.basename)

        self.wavlm = AudioEmotionWavLM(model_dir=WAVLM_DIR)

    def _opensmile_probs_from_csv(self, wav_path: str) -> np.ndarray:
        base = os.path.basename(wav_path)
        rows = self.df_feat[self.df_feat["__base__"] == base]

        if len(rows) == 0:
            raise ValueError(
                f"OpenSMILE features not found in CSV for file '{base}'. "
                f"Make sure the filename exists in {FEATURE_CSV}."
            )

        # If duplicates exist, just take first
        row = rows.iloc[[0]]

        missing = [c for c in self.feat_cols if c not in row.columns]
        if missing:
            raise ValueError(f"Missing required OpenSMILE columns: {missing[:10]}...")

        X = row[self.feat_cols].values
        p = self.opensmile_pipe.predict_proba(X)[0]  # (8,)
        return np.asarray(p, dtype=float)

    def predict_proba(self, wav_path: str) -> np.ndarray:
        p_wavlm = normalize(np.asarray(self.wavlm.predict_proba(wav_path), dtype=float))
        p_os = normalize(self._opensmile_probs_from_csv(wav_path))

        p_final = normalize(self.alpha * p_wavlm + (1.0 - self.alpha) * p_os)
        return p_final

    def predict(self, wav_path: str, top_k: int = 3) -> dict:
        if not os.path.exists(wav_path):
            raise FileNotFoundError(f"WAV not found: {wav_path}")

        probs = self.predict_proba(wav_path)
        idx = int(np.argmax(probs))
        label = LABELS[idx]
        conf = float(probs[idx])

        k = max(1, min(int(top_k), len(LABELS)))
        top_idx = np.argsort(-probs)[:k]
        top = [(LABELS[int(i)], float(probs[int(i)])) for i in top_idx]

        return {
            "label": label,
            "confidence": conf,
            "alpha": self.alpha,
            "top_k": top,
            "probs": probs.tolist(),
        }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print('Usage: python -m src.fusion.infer_fusion_audio "path\\to\\file.wav"')
        raise SystemExit(1)

    wav_path = sys.argv[1]
    infer = AudioEmotionFusionInfer()
    print(infer.predict(wav_path, top_k=3))


