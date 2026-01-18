import numpy as np

class LateFusion:
    def __init__(self, alpha=0.2):
        self.alpha = float(alpha)

    def fuse(self, p_text: np.ndarray, p_audio: np.ndarray):
        if p_text.sum() == 0 and p_audio.sum() == 0:
            raise ValueError("Both probability vectors are zero.")
        p_text = p_text / (p_text.sum() + 1e-9)
        p_audio = p_audio / (p_audio.sum() + 1e-9)
        p = self.alpha * p_text + (1 - self.alpha) * p_audio
        return p / (p.sum() + 1e-9)
