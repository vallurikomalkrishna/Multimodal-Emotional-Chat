import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import json
import os

from src.text_emotion.infer_text import TextEmotion

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

def main():
    # Same CSV we used for training preparation
    df = pd.read_csv("data/ravdess/ravdess_text_mapped.csv")

    # Use SAME split logic (stratify on label)
    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["mapped_label"], random_state=42
    )

    X_test = test_df["text"].tolist()
    y_test = test_df["mapped_label"].tolist()

    clf = TextEmotion("models/text_emotion/ravdess_roberta")

    y_pred = []
    for t in X_test:
        probs = clf.predict_proba(t)
        top = clf.labels[int(np.argmax(probs))]
        y_pred.append(top)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, labels=LABELS, output_dict=True)

    os.makedirs("results", exist_ok=True)

    metrics = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": report
    }
    with open("results/ravdess_text_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Accuracy:", acc)
    print("Macro F1:", macro_f1)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)

    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("RAVDESS Text Emotion – Confusion Matrix")
    plt.xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    plt.yticks(range(len(LABELS)), LABELS)
    plt.colorbar()
    plt.tight_layout()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig("results/ravdess_text_confusion_matrix.png", dpi=300)
    plt.close()

    print("Saved metrics to results/ravdess_text_metrics.json")
    print("Saved confusion matrix to results/ravdess_text_confusion_matrix.png")

if __name__ == "__main__":
    main()
