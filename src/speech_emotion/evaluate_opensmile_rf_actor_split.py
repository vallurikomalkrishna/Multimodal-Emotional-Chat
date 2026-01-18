import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

FEATURE_CSV = os.path.join("data", "ravdess", "ravdess_opensmile_eGeMAPS.csv")
BUNDLE_PATH = os.path.join("models", "speech_emotion", "opensmile_rf_actor_split", "opensmile_rf_actor_split.joblib")


def infer_actor_from_fs(filename: str, audio_root: str) -> int | None:
    for actor in range(1, 25):
        p = os.path.join(audio_root, f"Actor_{actor:02d}", filename)
        if os.path.exists(p):
            return actor
    return None


def main():
    if not os.path.exists(BUNDLE_PATH):
        raise FileNotFoundError(f"Model bundle not found: {BUNDLE_PATH}")
    if not os.path.exists(FEATURE_CSV):
        raise FileNotFoundError(f"Feature CSV not found: {FEATURE_CSV}")

    bundle = joblib.load(BUNDLE_PATH)
    pipe = bundle["model"]
    feat_cols = bundle["feature_columns"]
    audio_root = bundle.get("audio_root", os.path.join("data", "ravdess"))

    df = pd.read_csv(FEATURE_CSV)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["filename"] = df["filename"].astype(str)

    # infer actor id by scanning folders (same as training logic)
    actor_map = {}
    for actor in range(1, 25):
        actor_folder = os.path.join(audio_root, f"Actor_{actor:02d}")
        if os.path.isdir(actor_folder):
            for fn in os.listdir(actor_folder):
                actor_map[fn] = actor

    df["actor_id"] = df["filename"].map(actor_map)
    if df["actor_id"].isna().any():
        # fallback slower
        df.loc[df["actor_id"].isna(), "actor_id"] = df.loc[df["actor_id"].isna(), "filename"].apply(
            lambda fn: infer_actor_from_fs(fn, audio_root)
        )

    df = df.dropna(subset=["actor_id"]).copy()
    df["actor_id"] = df["actor_id"].astype(int)

    # test = actors 21-24
    test_df = df[df["actor_id"] >= 21].copy()

    X_test = test_df[feat_cols].astype(np.float32).values
    y_test = test_df["label"].values

    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("\n=== OpenSMILE + RF (Actor-split) Evaluation ===")
    print("Test size:", len(y_test))
    print("Accuracy :", acc)
    print("Macro F1 :", macro_f1)
    print("\nPer-class report:")
    print(classification_report(y_test, y_pred, labels=LABELS, digits=3))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_test, y_pred, labels=LABELS))

if __name__ == "__main__":
    main()
