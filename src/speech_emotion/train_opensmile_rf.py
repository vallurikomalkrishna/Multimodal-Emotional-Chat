import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FEAT_CSV = os.path.join(ROOT, "data", "ravdess", "ravdess_opensmile_eGeMAPS.csv")
MODEL_DIR = os.path.join(ROOT, "models", "speech_emotion", "opensmile_rf")

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]


def main():
    if not os.path.isfile(FEAT_CSV):
        raise FileNotFoundError(f"Feature CSV not found: {FEAT_CSV}")

    df = pd.read_csv(FEAT_CSV)

    # Features: everything except helper columns
    feature_cols = [c for c in df.columns if c not in ["filename", "label"]]
    X = df[feature_cols].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
    )

    print("🌲 Training RandomForest on OpenSMILE features...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("OpenSMILE RF accuracy   :", acc)
    print("OpenSMILE RF macro F1   :", macro_f1)
    print("\nPer-class report:")
    print(classification_report(y_test, y_pred, labels=LABELS))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "feature_cols": feature_cols,
        },
        os.path.join(MODEL_DIR, "opensmile_rf.joblib")
    )

    print("✅ Saved OpenSMILE RF model to:", MODEL_DIR)


if __name__ == "__main__":
    main()
