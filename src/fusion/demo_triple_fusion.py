import sys
import os
import numpy as np

from src.text_emotion.speech_to_text_emotion import SpeechToTextEmotion
from src.speech_emotion.infer_audio import AudioEmotion
from src.speech_emotion.infer_audio_opensmile import AudioEmotionOpenSmile

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]


def fuse_three(p_text, p_os, p_w2v, w_text, w_os, w_w2v):
    """
    Late fusion of three probability vectors.
    Weights should sum to 1.0.
    """
    p_text = np.asarray(p_text, dtype=float)
    p_os   = np.asarray(p_os, dtype=float)
    p_w2v  = np.asarray(p_w2v, dtype=float)

    # Normalise each branch
    p_text /= (p_text.sum() + 1e-9)
    p_os   /= (p_os.sum() + 1e-9)
    p_w2v  /= (p_w2v.sum() + 1e-9)

    p = w_text * p_text + w_os * p_os + w_w2v * p_w2v
    p /= (p.sum() + 1e-9)
    return p


def main():
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python -m src.fusion.demo_triple_fusion path/to/audio.wav text_model_dir")
        print("\nExample:")
        print("  python -m src.fusion.demo_triple_fusion "
              "data/ravdess/Actor_01/03-01-01-01-01-01-01.wav "
              "models/text_emotion/ravdess_roberta")
        sys.exit(1)

    audio_path = sys.argv[1]
    text_model_dir = sys.argv[2]

    here = os.path.dirname(__file__)
    root = os.path.abspath(os.path.join(here, "..", ".."))

    # Model dirs
    w2v_dir       = os.path.join(root, "models", "speech_emotion", "w2v2")
    opensmile_dir = os.path.join(root, "models", "speech_emotion", "opensmile_rf")

    print("Loading SpeechToTextEmotion (Whisper + text model)...")
    ste = SpeechToTextEmotion(
        asr_model_name="base",
        text_model_dir=text_model_dir,
    )

    print("Loading Wav2Vec2 audio model from:", w2v_dir)
    audio_w2v = AudioEmotion(w2v_dir)

    print("Loading OpenSMILE RF audio model from:", opensmile_dir)
    audio_os = AudioEmotionOpenSmile(opensmile_dir)

    # --- Text branch ---
    text_result = ste.predict_proba(audio_path)
    p_text = text_result["probs"]
    transcript = text_result["transcript"]
    pred_text = text_result["top_label"]

    # --- Deep audio (Wav2Vec2) branch ---
    p_w2v = audio_w2v.predict_proba(audio_path)
    pred_w2v = LABELS[int(np.argmax(p_w2v))]

    # --- Handcrafted audio (OpenSMILE RF) branch ---
    p_os = audio_os.predict_proba(audio_path)
    # RF was trained directly on string labels, so its classes_ are the label names
    if hasattr(audio_os.model, "classes_"):
        pred_os = audio_os.model.classes_[int(np.argmax(p_os))]
    else:
        pred_os = LABELS[int(np.argmax(p_os))]

    # === Final fusion weights (from validation accuracies) ===
    # Text (Whisper + RoBERTa): ~0.183 accuracy -> downweighted
    # OpenSMILE + RF:           ~0.985 accuracy
    # Wav2Vec2:                  ~0.783 accuracy
    #
    # After adjustment and normalisation we use:
    w_text = 0.06   # 6% from text branch
    w_os   = 0.44   # 44% from OpenSMILE RF
    w_w2v  = 0.50   # 50% from Wav2Vec2

    print("\n[INFO] Using fusion weights:")
    print(f"  w_text = {w_text:.2f}, w_os = {w_os:.2f}, w_w2v = {w_w2v:.2f}")

    # --- Fused prediction ---
    p_fused = fuse_three(
        p_text, p_os, p_w2v,
        w_text=w_text,
        w_os=w_os,
        w_w2v=w_w2v,
    )
    pred_fused = LABELS[int(np.argmax(p_fused))]

    print("\n=== Triple Fusion: Wav2Vec2 + OpenSMILE + Whisper+BERT ===")
    print("Audio path:", audio_path)
    print("Transcript:", transcript)

    print("\nText-only (Whisper + BERT) prediction:")
    print("  label :", pred_text)
    print("  probs :", np.round(p_text, 3).tolist())

    print("\nAudio-only (Wav2Vec2) prediction:")
    print("  label :", pred_w2v)
    print("  probs :", np.round(p_w2v, 3).tolist())

    print("\nAudio-only (OpenSMILE + RF) prediction:")
    print("  label :", pred_os)
    print("  probs :", np.round(p_os, 3).tolist())

    print("\nFused prediction (weights shown above):")
    print("  label :", pred_fused)
    print("  probs :", np.round(p_fused, 3).tolist())


if __name__ == "__main__":
    main()
