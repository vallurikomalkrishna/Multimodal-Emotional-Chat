import os
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from src.speech_emotion.infer_audio1 import AudioEmotionWavLM, LABELS



def split_df(df: pd.DataFrame, seed: int = 42):
    train = df.sample(frac=0.8, random_state=seed)
    temp = df.drop(train.index)
    val = temp.sample(frac=0.5, random_state=seed)
    test = temp.drop(val.index)
    return train, val, test


def main():
    CSV_PATH = "data/ravdess/index.csv"
    MODEL_DIR = "models/speech_emotion/wavlm"
    SEED = 42

    SAVE_PRED_CSV = True
    OUT_CSV = "results/wavlm_test_predictions.csv"

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")
    if not os.path.exists(MODEL_DIR):
        raise FileNotFoundError(f"Model dir not found: {MODEL_DIR}")

    df = pd.read_csv(CSV_PATH)
    if not {"path", "label"} <= set(df.columns):
        raise ValueError("CSV must have 'path' and 'label' columns")

    train_df, val_df, test_df = split_df(df, seed=SEED)

    infer = AudioEmotionWavLM(model_dir=MODEL_DIR)

    y_true = []
    y_pred = []
    rows = []

    print(f"Evaluating test set: {len(test_df)} files")

    for i, row in enumerate(test_df.itertuples(index=False), start=1):
        path = getattr(row, "path")
        true_label = getattr(row, "label")

        # inference
        out = infer.predict(path, top_k=3)
        pred_label = out["label"]
        probs = out["probs"]

        y_true.append(true_label)
        y_pred.append(pred_label)

        rows.append({
            "path": path,
            "true_label": true_label,
            "pred_label": pred_label,
            **{f"p_{LABELS[j]}": probs[j] for j in range(len(LABELS))}
        })

        if i % 25 == 0:
            print(f"  done {i}/{len(test_df)}")

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print("\n=== TEST RESULTS (WavLM) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=LABELS, target_names=LABELS, digits=3))

    print("Confusion Matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(cm)

    if SAVE_PRED_CSV:
        os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        print(f"\nSaved predictions to: {OUT_CSV}")


if __name__ == "__main__":
    main()
