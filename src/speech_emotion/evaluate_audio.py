import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import json
import os

from src.speech_emotion.infer_audio import AudioEmotion

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

def main():
    df = pd.read_csv("data/ravdess/index.csv")

    # Use same split logic as train_ser_w2v2.py
    train = df.sample(frac=0.8, random_state=42)
    temp  = df.drop(train.index)
    val   = temp.sample(frac=0.5, random_state=42)
    test  = temp.drop(val.index)

    X_test = test["path"].tolist()
    y_test = test["label"].tolist()

    clf = AudioEmotion("models/speech_emotion/w2v2")

    y_pred = []
    for p in X_test:
        probs = clf.predict_proba(p)
        top = clf.labels[int(np.argmax(probs))]
        y_pred.append(top)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, labels=LABELS, output_dict=True)

    os.makedirs("results", exist_ok=True)

    metrics = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": report
    }
    with open("results/audio_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Accuracy:", acc)
    print("Macro F1:", macro_f1)

    cm = confusion_matrix(y_test, y_pred, labels=LABELS)

    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Speech Emotion – Confusion Matrix (RAVDESS)")
    plt.xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    plt.yticks(range(len(LABELS)), LABELS)
    plt.colorbar()
    plt.tight_layout()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig("results/audio_confusion_matrix.png", dpi=300)
    plt.close()

    print("Saved metrics to results/audio_metrics.json")
    print("Saved confusion matrix to results/audio_confusion_matrix.png")

if __name__ == "__main__":
    main()
