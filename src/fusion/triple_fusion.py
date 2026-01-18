# src/fusion/triple_fusion.py
import numpy as np


class TripleFusion:
    """
    Weighted late fusion for 3 probability vectors:
    - p_text (Whisper transcript -> text emotion model)
    - p_os   (OpenSMILE + RF)
    - p_w2v  (Wav2Vec2 deep audio)

    Supports p_* as:
      - np.ndarray
      - list
      - dict containing {"probs": [...]}
    """

    def __init__(self, w_text: float = 0.15, w_os: float = 0.25, w_w2v: float = 0.60):
        w_text = float(w_text)
        w_os = float(w_os)
        w_w2v = float(w_w2v)

        s = w_text + w_os + w_w2v
        if s <= 0:
            raise ValueError("Fusion weights must sum to a positive number.")

        # normalize weights
        self.w_text = w_text / s
        self.w_os = w_os / s
        self.w_w2v = w_w2v / s

    def _to_probs(self, x):
        # Accept dict {"probs":[...]} OR list/np-array
        if isinstance(x, dict):
            # prefer "probs" key
            if "probs" in x:
                x = x["probs"]
            # fallback
            elif "p" in x:
                x = x["p"]
        return np.asarray(x, dtype=np.float32)

    def fuse(self, p_text, p_os, p_w2v) -> np.ndarray:
        p_text = self._to_probs(p_text)
        p_os = self._to_probs(p_os)
        p_w2v = self._to_probs(p_w2v)

        if p_text.ndim != 1 or p_os.ndim != 1 or p_w2v.ndim != 1:
            raise ValueError("All probability vectors must be 1D.")

        if not (len(p_text) == len(p_os) == len(p_w2v)):
            raise ValueError(
                f"Probability length mismatch: text={len(p_text)}, os={len(p_os)}, w2v={len(p_w2v)}"
            )

        # normalize each input (safe)
        p_text = p_text / (p_text.sum() + 1e-9)
        p_os = p_os / (p_os.sum() + 1e-9)
        p_w2v = p_w2v / (p_w2v.sum() + 1e-9)

        # weighted fusion
        p = self.w_text * p_text + self.w_os * p_os + self.w_w2v * p_w2v
        return p / (p.sum() + 1e-9)
