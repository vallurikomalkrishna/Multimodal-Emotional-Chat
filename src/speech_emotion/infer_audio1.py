import os
import numpy as np
import torch
import librosa

from transformers import WavLMForSequenceClassification, Wav2Vec2FeatureExtractor


LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


class AudioEmotionWavLM:
    """
    Inference helper for WavLM emotion classification.

    Expects a fine-tuned model directory containing:
    - config.json
    - model weights
    - preprocessor_config.json (feature extractor)
    """

    def __init__(self, model_dir: str = "models/speech_emotion/wavlm", target_sr: int = 16000, max_duration_s: float = 5.0):
        self.model_dir = model_dir
        self.target_sr = int(target_sr)
        self.max_samples = int(self.target_sr * float(max_duration_s))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_dir)
        self.model = WavLMForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
        self.model.eval()

    def _load_audio(self, path: str) -> np.ndarray:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Audio file not found: {path}")

        speech, _ = librosa.load(path, sr=self.target_sr, mono=True)

        # Trim / pad to fixed max length (same behaviour as training: truncate)
        if len(speech) > self.max_samples:
            speech = speech[: self.max_samples]

        # If empty (rare edge case)
        if speech.size == 0:
            speech = np.zeros((min(self.max_samples, self.target_sr),), dtype=np.float32)

        return speech.astype(np.float32)

    @torch.inference_mode()
    def predict_proba(self, audio_path: str) -> np.ndarray:
        """
        Returns probability vector of shape (8,).
        """
        speech = self._load_audio(audio_path)

        inputs = self.feature_extractor(
            speech,
            sampling_rate=self.target_sr,
            return_tensors="pt",
            padding=True,
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        logits = self.model(**inputs).logits  # (1, 8)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]
        return probs

    @torch.inference_mode()
    def predict(self, audio_path: str, top_k: int = 3) -> dict:
        """
        Returns a dict with:
        - label
        - confidence
        - probs (list)
        - top_k (list of tuples)
        """
        probs = self.predict_proba(audio_path)
        idx = int(np.argmax(probs))
        label = LABELS[idx]
        conf = float(probs[idx])

        k = int(max(1, min(top_k, len(LABELS))))
        top_idx = np.argsort(-probs)[:k]
        top = [(LABELS[int(i)], float(probs[int(i)])) for i in top_idx]

        return {
            "label": label,
            "confidence": conf,
            "probs": probs.tolist(),
            "top_k": top,
        }


if __name__ == "__main__":
    # quick manual test:
    # python -m src.speech_emotion.infer_audio path/to/file.wav
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m src.speech_emotion.infer_audio <audio_path>")
        raise SystemExit(1)

    audio_path = sys.argv[1]
    infer = AudioEmotionWavLM(model_dir="models/speech_emotion/wavlm")
    out = infer.predict(audio_path, top_k=3)
    print(out)
