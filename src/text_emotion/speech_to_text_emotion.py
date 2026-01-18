import os
os.environ["PATH"] += r";C:\Users\vallu\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_8.0.1.0_x64\ffmpeg-8.0.1-full_build\bin"

import numpy as np
import whisper

from src.text_emotion.infer_text import TextEmotion


class SpeechToTextEmotion:
    """
    Non-destructive pipeline:
      audio (.wav) -> Whisper transcript -> TextEmotion probabilities

    This class ONLY loads existing models (Whisper + your fine-tuned text model).
    It does NOT retrain or overwrite anything.
    """

    def __init__(self, asr_model_name: str, text_model_dir: str):
        """
        asr_model_name: Whisper model name ("tiny", "base", "small", "medium", "large", ...)
        text_model_dir: path to your existing fine-tuned text emotion model directory,
                        e.g. "models/text_emotion/ravdess_bart"
                             "models/text_emotion/ravdess_roberta"
                             "models/text_emotion/roberta"
        """
        if not text_model_dir:
            raise ValueError("You must provide text_model_dir (path to your fine-tuned text model).")

        # Just check the folder exists – we don't modify it.
        if not os.path.isdir(text_model_dir):
            raise FileNotFoundError(f"text_model_dir does not exist: {text_model_dir}")

        self.text_model_dir = text_model_dir

        # Load Whisper ASR model (read-only)
        print(f"[SpeechToTextEmotion] Loading Whisper ASR model: {asr_model_name}")
        self.asr = whisper.load_model(asr_model_name)

        # Load your existing text emotion model (read-only)
        print(f"[SpeechToTextEmotion] Loading text emotion model from: {text_model_dir}")
        self.text_emotion = TextEmotion(text_model_dir)

    def transcribe(self, audio_path: str) -> str:
        """
        Run Whisper ASR on the given audio file and return transcript text.
        Does not save or change anything.
        """
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # fp16=False is safer on CPU, avoids warnings
        result = self.asr.transcribe(audio_path, fp16=False)
        text = (result.get("text") or "").strip()
        return text

    def predict_proba(self, audio_path: str) -> dict:
        """
        Full pipeline:
          - Transcribe audio with Whisper
          - Run text emotion model on transcript

        Returns a dict:
          {
            "transcript": str,
            "probs": np.ndarray shape (8,),
            "labels": List[str],
            "top_label": str | None,
            "top_confidence": float
          }
        """
        transcript = self.transcribe(audio_path)
        if not transcript:
            # No text -> return zeros but DO NOT crash
            probs = np.zeros(len(self.text_emotion.labels), dtype=float)
            return {
                "transcript": "",
                "probs": probs,
                "labels": self.text_emotion.labels,
                "top_label": None,
                "top_confidence": 0.0,
            }

        probs = self.text_emotion.predict_proba(transcript)
        probs = np.asarray(probs, dtype=float)
        idx = int(np.argmax(probs))
        top_label = self.text_emotion.labels[idx]
        top_conf = float(probs[idx])

        return {
            "transcript": transcript,
            "probs": probs,
            "labels": self.text_emotion.labels,
            "top_label": top_label,
            "top_confidence": top_conf,
        }
