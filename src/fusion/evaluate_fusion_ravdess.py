import os
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

from src.text_emotion.infer_text import TextEmotion
from src.speech_emotion.infer_audio import AudioEmotion
from src.fusion.late_fusion import LateFusion

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

def main():
    # --------- Resolve project root (chatbot4) ----------
    # This file is: chatbot4/src/fusion/evaluate_fusion_ravdess.py
    # So root = three levels up.
    here = os.path.dirname(__file__)                # .../src/fusion
    root = os.path.abspath(os.path.join(here, "..", ".."))  # .../chatbot4

    # Paths relative to project root
    text_model_dir  = os.path.join(root, "models", "text_emotion", "ravdess_roberta")
    audio_model_dir = os.path.join(root, "models", "speech_emotion", "w2v2")

    index_csv       = os.path.join(root, "data", "ravdess", "index.csv")
    text_csv        = os.path.join(root, "data", "ravdess", "ravdess_text_mapped.csv")

    # --------- Sanity checks on paths ----------
    print("Project root:", root)
    print("Text model dir:", text_model_dir)
    print("Audio model dir:", audio_model_dir)
    print("Index CSV:", index_csv)
    print("Text CSV:", text_csv)

    if not os.path.isdir(text_model_dir):
        raise FileNotFoundError(f"Text model directory not found: {text_model_dir}")

    if not os.path.isdir(audio_model_dir):
        raise FileNotFoundError(
            f"Audio model directory not found: {audio_model_dir}\n"
            f"Check the folder name under: {os.path.join(root, 'models', 'speech_emotion')}"
        )

    if not os.path.isfile(index_csv):
        raise FileNotFoundError(f"RAVDESS index CSV not found: {index_csv}")

    if not os.path.isfile(text_csv):
        raise FileNotFoundError(f"RAVDESS text CSV not found: {text_csv}")

    # --------- Load data ----------
    df_audio = pd.read_csv(index_csv)
    df_text = pd.read_csv(text_csv)  # filename, mapped_label, text

    df_audio["filename"] = df_audio["path"].apply(lambda p: os.path.basename(str(p)))
    df_text = df_text[["filename", "text"]]

    df = df_audio.merge(df_text, on="filename", how="inner")

    N_SAMPLE = 120
    if len(df) > N_SAMPLE:
        df = df.sample(N_SAMPLE, random_state=42).reset_index(drop=True)

    print(f"Using {len(df)} samples for fusion evaluation")

    # --------- Load models ----------
    text_model = TextEmotion(text_model_dir)
    audio_model = AudioEmotion(audio_model_dir)

    results = []
    best_alpha = None
    best_acc = -1.0

    # --------- Sweep alpha ----------
    for alpha in np.linspace(0, 1, 11):
        fusion = LateFusion(alpha=float(alpha))
        y_true, y_pred_text, y_pred_audio, y_pred_fused = [], [], [], []

        for _, row in df.iterrows():
            label = row["label"]       # true emotion label string
            audio_path = row["path"]   # audio path (already full/relative from CSV)
            text = row["text"]         # transcript

            p_text = text_model.predict_proba(text)
            p_audio = audio_model.predict_proba(audio_path)
            p_fused = fusion.fuse(p_text, p_audio)

            pred_text = LABELS[int(np.argmax(p_text))]
            pred_audio = LABELS[int(np.argmax(p_audio))]
            pred_fused = LABELS[int(np.argmax(p_fused))]

            y_true.append(label)
            y_pred_text.append(pred_text)
            y_pred_audio.append(pred_audio)
            y_pred_fused.append(pred_fused)

        acc_text = accuracy_score(y_true, y_pred_text)
        acc_audio = accuracy_score(y_true, y_pred_audio)
        acc_fused = accuracy_score(y_true, y_pred_fused)

        results.append((alpha, acc_text, acc_audio, acc_fused))

        if acc_fused > best_acc:
            best_acc = acc_fused
            best_alpha = alpha

    print("alpha | text_acc | audio_acc | fused_acc")
    for alpha, at, aa, af in results:
        print(f"{alpha:4.1f} | {at:8.3f} | {aa:9.3f} | {af:9.3f}")

    print("\nBest fusion alpha:", best_alpha)
    print("Best fused accuracy:", best_acc)


if __name__ == "__main__":
    main()
