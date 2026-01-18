import torch, numpy as np, soundfile as sf
from transformers import AutoProcessor, AutoModelForAudioClassification
import librosa

class AudioEmotion:
    def __init__(self, path="models/speech_emotion/w2v2"):
        self.labels = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForAudioClassification.from_pretrained(path)
        self.model.eval()

    def predict_proba(self, wav_path: str) -> np.ndarray:
        audio, sr = sf.read(wav_path)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        if len(audio) < 16000:    # 1 second
            pad = 16000 - len(audio)
            audio = np.pad(audio, (0, pad))

        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")

        with torch.no_grad():
            logits = self.model(**inputs).logits[0].cpu().numpy()
            e = np.exp(logits - logits.max())
            return e / e.sum()
