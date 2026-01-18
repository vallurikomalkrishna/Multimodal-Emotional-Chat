import os
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

AUDIO_ROOT = os.path.join("data", "ravdess")
FEATURE_CSV = os.path.join("data", "ravdess", "ravdess_opensmile_eGeMAPS.csv")
OUT_DIR = os.path.join("models", "speech_emotion", "opensmile_rf_actor_split")


def extract_actor_id(s: str) -> int | None:
    m = re.search(r"Actor_(\d+)", str(s))
    return int(m.group(1)) if m else None


def resolve_audio_path(filename: str, actor_id: int | None) -> str:
    if actor_id is None:
        return os.path.join(AUDIO_ROOT, filename)
    actor_folder = f"Actor_{actor_id:02d}"
    return os.path.join(AUDIO_ROOT, actor_folder, filename)


def main():
    if not os.path.exists(FEATURE_CSV):
        raise FileNotFoundError(f"Feature CSV not found: {FEATURE_CSV}")

    df = pd.read_csv(FEATURE_CSV)

    required = {"filename", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Feature CSV must contain columns: {required}. Found: {set(df.columns)}")

    # labels
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    unknown = sorted(set(df["label"].unique()) - set(LABELS))
    if unknown:
        raise ValueError(f"Unknown labels found in CSV: {unknown}")

    # actor ids
    df["actor_id"] = df["filename"].apply(extract_actor_id)

    if df["actor_id"].isna().any():
        print("[INFO] actor_id missing in filename for some rows. Inferring by scanning folders...")
        actor_map = {}
        for actor in range(1, 25):
            actor_folder = os.path.join(AUDIO_ROOT, f"Actor_{actor:02d}")
            if os.path.isdir(actor_folder):
                for fn in os.listdir(actor_folder):
                    actor_map[fn] = actor
        df["actor_id"] = df["filename"].map(actor_map)

    if df["actor_id"].isna().any():
        missing = df[df["actor_id"].isna()]["filename"].head(10).tolist()
        raise ValueError(
            "Could not infer actor_id for some files. Example missing filenames:\n"
            + "\n".join(missing)
            + f"\n\nCheck that AUDIO_ROOT is correct: {AUDIO_ROOT}"
        )

    df["actor_id"] = df["actor_id"].astype(int)
    df["wav_path"] = df.apply(lambda r: resolve_audio_path(r["filename"], r["actor_id"]), axis=1)

    drop_cols = {"label", "filename", "actor_id", "wav_path"}
    feat_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feat_cols].astype(np.float32).values
    y = df["label"].values
    actors = df["actor_id"].values

    # Actor-wise split
    train_mask = actors <= 20
    test_mask  = actors >= 21

    X_train, y_train = X[train_mask], y[train_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    print("=== Actor-wise split ===")
    print("Train actors:", sorted(set(actors[train_mask])))
    print("Test actors :", sorted(set(actors[test_mask])))
    print("Train size  :", len(y_train))
    print("Test size   :", len(y_test))

    # ---- OPTIONAL augmentation (still same model) ----
    # Helps generalize across speakers by adding tiny noise to training features
    AUGMENT = True
    if AUGMENT:
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 0.01, size=X_train.shape).astype(np.float32)
        X_train = np.vstack([X_train, X_train + noise])
        y_train = np.concatenate([y_train, y_train])
        print(f"[INFO] Augmented training data -> {len(y_train)} samples")

    # ---- Pipeline: scaling + feature selection + RF ----
    # Choose k (start 60/80; you can try 40..88)
    K_BEST = 80

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("kbest", SelectKBest(score_func=f_classif, k=K_BEST)),
        ("rf", RandomForestClassifier(
            n_estimators=600,              # more stable than 200
            max_depth=18,                  # still limits memorization
            min_samples_split=6,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("\nTraining RandomForest (with scaling + SelectKBest)...")
    clf.fit(X_train, y_train)

    print("Evaluating...")
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("\n=== OpenSMILE + RF (Actor-wise split, improved) ===")
    print("Accuracy :", acc)
    print("Macro F1 :", macro_f1)

    print("\nPer-class report:")
    print(classification_report(y_test, y_pred, labels=LABELS, digits=3))

    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    # Save bundle
    os.makedirs(OUT_DIR, exist_ok=True)
    bundle = {
        "model": clf,  # pipeline (scaler + kbest + rf)
        "feature_columns": feat_cols,
        "labels": LABELS,
        "audio_root": AUDIO_ROOT,
        "feature_csv": FEATURE_CSV,
        "split": "train actors 1-20, test actors 21-24",
        "k_best": K_BEST,
        "augmented": AUGMENT
    }
    out_path = os.path.join(OUT_DIR, "opensmile_rf_actor_split.joblib")
    joblib.dump(bundle, out_path)
    print(f"\nSaved model bundle to: {out_path}")


if __name__ == "__main__":
    main()
