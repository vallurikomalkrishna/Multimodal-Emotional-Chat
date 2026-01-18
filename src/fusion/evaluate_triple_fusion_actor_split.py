import os
import re
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, classification_report

from src.text_emotion.speech_to_text_emotion import SpeechToTextEmotion
from src.speech_emotion.infer_audio import AudioEmotion
from src.speech_emotion.infer_opensmile_rf import OpenSmileRFEmotion
from src.fusion.triple_fusion import TripleFusion

LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


def extract_actor_id(path_or_str: str):
    m = re.search(r"Actor_(\d+)", str(path_or_str))
    return int(m.group(1)) if m else None


def get_text_probs(stt_out) -> np.ndarray:
    if isinstance(stt_out, dict):
        stt_out = stt_out.get("probs", stt_out)
    return np.asarray(stt_out, dtype=np.float32)


def main():
    INDEX_CSV = os.path.join("data", "ravdess", "index.csv")

    TEXT_MODEL_DIR = os.path.join("models", "text_emotion", "ravdess_roberta")
    AUDIO_W2V_DIR = os.path.join("models", "speech_emotion", "w2v2")
    OPENSML_RF_DIR = os.path.join("models", "speech_emotion", "opensmile_rf_actor_split")

    if not os.path.exists(INDEX_CSV):
        raise FileNotFoundError(f"Missing: {INDEX_CSV}")

    df = pd.read_csv(INDEX_CSV)

    # Use only test actors 21–24
    df["actor_id"] = df["path"].apply(extract_actor_id)
    df_test = df[df["actor_id"].isin([21, 22, 23, 24])].copy()

    N_SAMPLE = 120
    if len(df_test) > N_SAMPLE:
        df_test = df_test.sample(N_SAMPLE, random_state=42).reset_index(drop=True)

    print(f"Using {len(df_test)} samples (actors 21–24)")
    print("Loading models...")

    stt_text = SpeechToTextEmotion(asr_model_name="base", text_model_dir=TEXT_MODEL_DIR)
    w2v = AudioEmotion(AUDIO_W2V_DIR)
    opensmile = OpenSmileRFEmotion(OPENSML_RF_DIR)

    # ✅ YOUR REQUESTED WEIGHTS
    fusion = TripleFusion(
        w_text=0.10,
        w_os=0.20,
        w_w2v=0.70
    )

    y_true, y_text, y_os, y_w2v, y_fused = [], [], [], [], []

    for i, row in df_test.iterrows():
        true_label = str(row["label"]).strip().lower()
        audio_path = row["path"]

        out_text = stt_text.predict_proba(audio_path)
        p_text = get_text_probs(out_text)
        p_os = opensmile.predict_proba(audio_path)
        p_w2v = w2v.predict_proba(audio_path)

        p_fused = fusion.fuse(p_text, p_os, p_w2v)

        y_true.append(true_label)
        y_text.append(LABELS[int(np.argmax(p_text))])
        y_os.append(LABELS[int(np.argmax(p_os))])
        y_w2v.append(LABELS[int(np.argmax(p_w2v))])
        y_fused.append(LABELS[int(np.argmax(p_fused))])

        if i < 5:
            transcript = out_text.get("transcript") if isinstance(out_text, dict) else ""
            print(
                f"[{i+1}/{len(df_test)}] "
                f"{os.path.basename(audio_path)} | "
                f"true={true_label} | transcript='{transcript}'"
            )

    print("\n=== Actor-wise Triple Fusion Evaluation (Actors 21–24) ===")
    print(f"Text-only accuracy     : {accuracy_score(y_true, y_text):.3f}")
    print(f"OpenSMILE+RF accuracy  : {accuracy_score(y_true, y_os):.3f}")
    print(f"Wav2Vec2 accuracy      : {accuracy_score(y_true, y_w2v):.3f}")
    print(f"Triple-fusion accuracy : {accuracy_score(y_true, y_fused):.3f}")

    print("\nPer-class report (fusion):")
    print(classification_report(y_true, y_fused, labels=LABELS, digits=3))


if __name__ == "__main__":
    main()
