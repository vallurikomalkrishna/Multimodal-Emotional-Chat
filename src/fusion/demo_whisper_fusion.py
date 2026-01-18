import sys
import os
import numpy as np

from src.text_emotion.speech_to_text_emotion import SpeechToTextEmotion
from src.speech_emotion.infer_audio import AudioEmotion
from src.fusion.late_fusion import LateFusion

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]


def main():
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python -m src.fusion.demo_whisper_fusion path/to/audio.wav text_model_dir [alpha] [whisper_model]")
        print("\nExample:")
        print("  python -m src.fusion.demo_whisper_fusion "
              "data/ravdess/Actor_01/03-01-01-01-01-01-01.wav "
              "models/text_emotion/ravdess_roberta 0.2 base")
        sys.exit(1)

    audio_path = sys.argv[1]
    text_model_dir = sys.argv[2]
    alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
    whisper_model = sys.argv[4] if len(sys.argv) > 4 else "base"

    # Resolve project root for audio model
    here = os.path.dirname(__file__)                 # .../src/fusion
    root = os.path.abspath(os.path.join(here, "..", ".."))
    audio_model_dir = os.path.join(root, "models", "speech_emotion", "w2v2")

    # --- Load models (read-only) ---
    print("Loading SpeechToTextEmotion pipeline...")
    ste = SpeechToTextEmotion(
        asr_model_name=whisper_model,
        text_model_dir=text_model_dir,
    )

    print("Loading audio Wav2Vec2 emotion model from:", audio_model_dir)
    audio_model = AudioEmotion(audio_model_dir)

    fusion = LateFusion(alpha=alpha)

    # --- Text branch: Whisper + text emotion ---
    text_result = ste.predict_proba(audio_path)
    p_text = text_result["probs"]
    transcript = text_result["transcript"]
    pred_text = text_result["top_label"]

    # --- Audio branch: Wav2Vec2 ---
    p_audio = audio_model.predict_proba(audio_path)
    pred_audio = LABELS[int(np.argmax(p_audio))]

    # --- Fusion ---
    p_fused = fusion.fuse(p_text, p_audio)
    pred_fused = LABELS[int(np.argmax(p_fused))]

    # --- Print results ---
    print("\n=== Multimodal Emotion Fusion (Whisper + Text + Wav2Vec2) ===")
    print("Audio path:", audio_path)
    print("Transcript:", transcript)
    print(f"\nalpha (text weight) = {alpha}")

    print("\nText-only prediction:")
    print("  label     :", pred_text)
    print("  probs     :", np.round(p_text, 3).tolist())

    print("\nAudio-only prediction:")
    print("  label     :", pred_audio)
    print("  probs     :", np.round(p_audio, 3).tolist())

    print("\nFused prediction:")
    print("  label     :", pred_fused)
    print("  probs     :", np.round(p_fused, 3).tolist())


if __name__ == "__main__":
    main()
