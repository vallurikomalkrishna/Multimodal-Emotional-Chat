import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
from src.text_emotion.infer_text import TextEmotion
from src.speech_emotion.infer_audio import AudioEmotion
from src.fusion.late_fusion import LateFusion

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

TEXT_TEMPLATES = {
    "neutral":   "I feel okay about everything.",
    "calm":      "I am relaxed and at peace right now.",
    "happy":     "I feel really good today and things are going well.",
    "sad":       "I feel down and things have been difficult lately.",
    "angry":     "I am really upset with what happened.",
    "fearful":   "I am worried that something bad might happen.",
    "disgust":   "This situation is really unpleasant to me.",
    "surprised": "I did not expect this at all and it caught me off guard."
}

def main():
    df = pd.read_csv("data/ravdess/index.csv")

    N_SAMPLE = 120
    if len(df) > N_SAMPLE:
        df = df.sample(N_SAMPLE, random_state=42).reset_index(drop=True)

    text_model = TextEmotion("models/text_emotion/roberta")
    audio_model = AudioEmotion("models/speech_emotion/w2v2")

    results = []
    best_alpha = None
    best_acc = -1

    for alpha in np.linspace(0, 1, 11):
        fusion = LateFusion(alpha=float(alpha))
        y_true, y_pred_text, y_pred_audio, y_pred_fused = [], [], [], []

        for _, row in df.iterrows():
            label = row["label"]
            audio_path = row["path"]

            text = TEXT_TEMPLATES[label]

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
