import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from src.text_emotion.speech_to_text_emotion import SpeechToTextEmotion
from src.speech_emotion.infer_audio import AudioEmotion
from src.speech_emotion.infer_audio_opensmile import AudioEmotionOpenSmile

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INDEX_CSV = os.path.join(ROOT, "data", "ravdess", "index.csv")

TEXT_MODEL_DIR = os.path.join(ROOT, "models", "text_emotion", "ravdess_roberta")
W2V_DIR        = os.path.join(ROOT, "models", "speech_emotion", "w2v2")
OPENS_DIR      = os.path.join(ROOT, "models", "speech_emotion", "opensmile_rf")


def fuse_three(p_text, p_os, p_w2v, w_text, w_os, w_w2v):
    p_text = np.asarray(p_text, dtype=float)
    p_os   = np.asarray(p_os, dtype=float)
    p_w2v  = np.asarray(p_w2v, dtype=float)

    p_text /= (p_text.sum() + 1e-9)
    p_os   /= (p_os.sum() + 1e-9)
    p_w2v  /= (p_w2v.sum() + 1e-9)

    p = w_text * p_text + w_os * p_os + w_w2v * p_w2v
    p /= (p.sum() + 1e-9)
    return p


def main():
    print("Loading index:", INDEX_CSV)
    df = pd.read_csv(INDEX_CSV)

    # Optional: limit N to make it faster (Whisper is heavy)
    N_SAMPLE = 100   # or 120 like before; set None to use all
    if N_SAMPLE is not None and len(df) > N_SAMPLE:
        df = df.sample(N_SAMPLE, random_state=42).reset_index(drop=True)
        print(f"Using {N_SAMPLE} random samples for evaluation")

    print("Loading models...")
    ste = SpeechToTextEmotion(asr_model_name="base", text_model_dir=TEXT_MODEL_DIR)
    audio_w2v = AudioEmotion(W2V_DIR)
    audio_os  = AudioEmotionOpenSmile(OPENS_DIR)

    # Final fusion weights we decided:
    w_text = 0.06
    w_os   = 0.44
    w_w2v  = 0.50

    y_true = []
    y_pred_text = []
    y_pred_w2v = []
    y_pred_os = []
    y_pred_fused = []

    for i, row in df.iterrows():
        label = row["label"]
        audio_path = row["path"]

        print(f"[{i+1}/{len(df)}] {audio_path}  ->  {label}")

        # Text branch (Whisper + text model)
        t_res = ste.predict_proba(audio_path)
        p_text = t_res["probs"]
        pred_text = t_res["top_label"]

        # Deep audio (Wav2Vec2)
        p_w2v = audio_w2v.predict_proba(audio_path)
        pred_w2v = LABELS[int(np.argmax(p_w2v))]

        # Handcrafted audio (OpenSMILE + RF)
        p_os = audio_os.predict_proba(audio_path)
        pred_os = LABELS[int(np.argmax(p_os))]


        # Fused
        p_fused = fuse_three(p_text, p_os, p_w2v, w_text, w_os, w_w2v)
        pred_f = LABELS[int(np.argmax(p_fused))]

        y_true.append(label)
        y_pred_text.append(pred_text)
        y_pred_w2v.append(pred_w2v)
        y_pred_os.append(pred_os)
        y_pred_fused.append(pred_f)

    # Compute accuracies
    acc_text = accuracy_score(y_true, y_pred_text)
    acc_w2v  = accuracy_score(y_true, y_pred_w2v)
    acc_os   = accuracy_score(y_true, y_pred_os)
    acc_fuse = accuracy_score(y_true, y_pred_fused)

    print("\n=== Triple Fusion Evaluation on RAVDESS subset ===")
    print(f"Text-only (Whisper+BERT) accuracy   : {acc_text:.3f}")
    print(f"Wav2Vec2-only accuracy              : {acc_w2v:.3f}")
    print(f"OpenSMILE+RF-only accuracy          : {acc_os:.3f}")
    print(f"Triple-fusion accuracy              : {acc_fuse:.3f}")

    print("\nPer-class report (triple fusion):")
    print(classification_report(y_true, y_pred_fused, labels=LABELS))


if __name__ == "__main__":
    main()
