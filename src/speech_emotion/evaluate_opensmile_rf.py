import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Same label order you use everywhere
LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_DIR = os.path.join(ROOT, "models", "speech_emotion", "opensmile_rf")
FEAT_CSV  = os.path.join(ROOT, "data", "ravdess", "ravdess_opensmile_eGeMAPS.csv")


def main():
    bundle_path = os.path.join(MODEL_DIR, "opensmile_rf.joblib")
    if not os.path.isfile(bundle_path):
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}")

    print("Loading OpenSMILE RF bundle from:", bundle_path)
    bundle = joblib.load(bundle_path)
    clf = bundle["model"]
    feature_cols = bundle["feature_cols"]

    if not os.path.isfile(FEAT_CSV):
        raise FileNotFoundError(f"Feature CSV not found: {FEAT_CSV}")

    print("Loading feature CSV:", FEAT_CSV)
    df = pd.read_csv(FEAT_CSV)

    if not {"label"}.issubset(df.columns):
        raise ValueError("Feature CSV must contain a 'label' column.")

    # X = all feature columns used in training
    X = df[feature_cols].values
    y_true = df["label"].values

    print("Predicting on all RAVDESS samples with saved RF model...")
    y_pred = clf.predict(X)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print("\n=== OpenSMILE + RF Evaluation (on full RAVDESS feature set) ===")
    print("Accuracy :", acc)
    print("Macro F1 :", macro_f1)

    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, labels=LABELS))

    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=LABELS))


if __name__ == "__main__":
    main()
