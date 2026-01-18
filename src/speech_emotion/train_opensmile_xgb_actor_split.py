# # src/speech_emotion/train_opensmile_xgb_actor_split.py
# import os
# import re
# import joblib
# import numpy as np
# import pandas as pd

# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler
# from sklearn.pipeline import Pipeline
# from sklearn.feature_selection import SelectKBest, f_classif
# from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
# from sklearn.utils.class_weight import compute_class_weight

# from xgboost import XGBClassifier

# LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
# LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
# ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}

# AUDIO_ROOT = os.path.join("data", "ravdess")
# FEATURE_CSV = os.path.join("data", "ravdess", "ravdess_opensmile_eGeMAPS.csv")
# OUT_DIR = os.path.join("models", "speech_emotion", "opensmile_xgb_actor_split")


# def extract_actor_id(s: str) -> int | None:
#     m = re.search(r"Actor_(\d+)", str(s))
#     return int(m.group(1)) if m else None


# def infer_actor_ids_by_scanning(df: pd.DataFrame) -> pd.Series:
#     print("[INFO] actor_id missing in filename for some rows. Inferring by scanning folders...")
#     actor_map = {}
#     for actor in range(1, 25):
#         actor_folder = os.path.join(AUDIO_ROOT, f"Actor_{actor:02d}")
#         if os.path.isdir(actor_folder):
#             for fn in os.listdir(actor_folder):
#                 actor_map[fn] = actor
#     return df["filename"].map(actor_map)


# def main():
#     if not os.path.exists(FEATURE_CSV):
#         raise FileNotFoundError(f"Feature CSV not found: {FEATURE_CSV}")

#     df = pd.read_csv(FEATURE_CSV)

#     required = {"filename", "label"}
#     if not required.issubset(df.columns):
#         raise ValueError(f"Feature CSV must contain columns: {required}. Found: {set(df.columns)}")

#     df["label"] = df["label"].astype(str).str.strip().str.lower()
#     unknown = sorted(set(df["label"].unique()) - set(LABELS))
#     if unknown:
#         raise ValueError(f"Unknown labels found in CSV: {unknown}")

#     # Actor id
#     df["actor_id"] = df["filename"].apply(extract_actor_id)
#     if df["actor_id"].isna().any():
#         df["actor_id"] = (
#             df["actor_id"]
#             .fillna(infer_actor_ids_by_scanning(df))
#             .infer_objects(copy=False)  # avoids pandas FutureWarning
#         )

#     if df["actor_id"].isna().any():
#         missing = df[df["actor_id"].isna()]["filename"].head(10).tolist()
#         raise ValueError(
#             "Could not infer actor_id for some files. Example missing filenames:\n"
#             + "\n".join(missing)
#             + f"\nCheck AUDIO_ROOT: {AUDIO_ROOT}"
#         )

#     df["actor_id"] = df["actor_id"].astype(int)

#     # Features
#     drop_cols = {"label", "filename", "actor_id", "wav_path"}
#     feat_cols = [c for c in df.columns if c not in drop_cols]

#     X = df[feat_cols].values

#     # IMPORTANT: XGBoost multiclass expects integer classes 0..num_class-1
#     y = df["label"].map(LABEL2ID).astype(int).values
#     actors = df["actor_id"].values

#     # Actor split
#     train_mask = actors <= 20
#     test_mask = actors >= 21

#     X_train, y_train = X[train_mask], y[train_mask]
#     X_test, y_test = X[test_mask], y[test_mask]

#     print("=== Actor-wise split ===")
#     print("Train actors:", sorted(set(actors[train_mask])))
#     print("Test actors :", sorted(set(actors[test_mask])))
#     print("Train size  :", len(y_train))
#     print("Test size   :", len(y_test))

#     # Sample weights for imbalance
#     classes = np.arange(len(LABELS))
#     cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
#     cw_map = {c: w for c, w in zip(classes, cw)}
#     sample_weight = np.array([cw_map[c] for c in y_train], dtype=np.float32)

#     # Pipeline
#     pipe = Pipeline(
#         steps=[
#             ("imputer", SimpleImputer(strategy="median")),
#             ("scaler", StandardScaler()),
#             ("select", SelectKBest(score_func=f_classif, k=60)),  # try 40/60/80
#             ("xgb", XGBClassifier(
#                 n_estimators=600,
#                 learning_rate=0.05,
#                 max_depth=6,
#                 subsample=0.85,
#                 colsample_bytree=0.85,
#                 reg_lambda=1.0,
#                 reg_alpha=0.0,
#                 min_child_weight=2,
#                 gamma=0.0,
#                 objective="multi:softprob",
#                 num_class=len(LABELS),
#                 eval_metric="mlogloss",
#                 tree_method="hist",
#                 random_state=42,
#                 n_jobs=-1
#             ))
#         ]
#     )

#     print("\nTraining XGBoost...")
#     pipe.fit(X_train, y_train, xgb__sample_weight=sample_weight)

#     print("Evaluating...")
#     y_pred = pipe.predict(X_test)

#     # Convert back to string labels for readable metrics
#     y_test_lbl = np.array([ID2LABEL[i] for i in y_test])
#     y_pred_lbl = np.array([ID2LABEL[i] for i in y_pred])

#     acc = accuracy_score(y_test_lbl, y_pred_lbl)
#     macro_f1 = f1_score(y_test_lbl, y_pred_lbl, average="macro")

#     print("\n=== OpenSMILE + XGBoost (Actor-wise split) ===")
#     print("Accuracy :", acc)
#     print("Macro F1 :", macro_f1)

#     print("\nPer-class report:")
#     print(classification_report(y_test_lbl, y_pred_lbl, labels=LABELS, digits=3))

#     cm = confusion_matrix(y_test_lbl, y_pred_lbl, labels=LABELS)
#     print("Confusion matrix (rows=true, cols=pred):")
#     print(cm)

#     # Save bundle
#     os.makedirs(OUT_DIR, exist_ok=True)
#     bundle = {
#         "model": pipe,  # pipeline
#         "feature_columns": feat_cols,
#         "labels": LABELS,
#         "label2id": LABEL2ID,
#         "id2label": ID2LABEL,
#         "feature_csv": FEATURE_CSV,
#         "split": "train actors 1-20, test actors 21-24",
#         "algo": "xgboost"
#     }
#     out_path = os.path.join(OUT_DIR, "opensmile_xgb_actor_split.joblib")
#     joblib.dump(bundle, out_path)
#     print(f"\nSaved model bundle to: {out_path}")


# if __name__ == "__main__":
#     main()


import os
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from xgboost import XGBClassifier

LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}

AUDIO_ROOT = os.path.join("data", "ravdess")
FEATURE_CSV = os.path.join("data", "ravdess", "ravdess_opensmile_eGeMAPS.csv")

# ✅ new output dir (so you keep old model too)
OUT_DIR = os.path.join("models", "speech_emotion", "opensmile_xgb_actor_split_18_20")


def extract_actor_id(s: str) -> int | None:
    m = re.search(r"Actor_(\d+)", str(s))
    return int(m.group(1)) if m else None


def infer_actor_ids_by_scanning(df: pd.DataFrame) -> pd.Series:
    print("[INFO] actor_id missing in filename for some rows. Inferring by scanning folders...")
    actor_map = {}
    for actor in range(1, 25):
        actor_folder = os.path.join(AUDIO_ROOT, f"Actor_{actor:02d}")
        if os.path.isdir(actor_folder):
            for fn in os.listdir(actor_folder):
                actor_map[fn] = actor
    return df["filename"].map(actor_map)


def main():
    if not os.path.exists(FEATURE_CSV):
        raise FileNotFoundError(f"Feature CSV not found: {FEATURE_CSV}")

    df = pd.read_csv(FEATURE_CSV)

    required = {"filename", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Feature CSV must contain columns: {required}. Found: {set(df.columns)}")

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    unknown = sorted(set(df["label"].unique()) - set(LABELS))
    if unknown:
        raise ValueError(f"Unknown labels found in CSV: {unknown}")

    # Actor id
    df["actor_id"] = df["filename"].apply(extract_actor_id)
    if df["actor_id"].isna().any():
        df["actor_id"] = (
            df["actor_id"]
            .fillna(infer_actor_ids_by_scanning(df))
            .infer_objects(copy=False)
        )

    if df["actor_id"].isna().any():
        missing = df[df["actor_id"].isna()]["filename"].head(10).tolist()
        raise ValueError(
            "Could not infer actor_id for some files. Example missing filenames:\n"
            + "\n".join(missing)
            + f"\nCheck AUDIO_ROOT: {AUDIO_ROOT}"
        )

    df["actor_id"] = df["actor_id"].astype(int)

    # Features
    drop_cols = {"label", "filename", "actor_id", "wav_path"}
    feat_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feat_cols].values
    y = df["label"].map(LABEL2ID).astype(int).values
    actors = df["actor_id"].values

    # ✅ split that matches fusion
    train_mask = actors <= 18
    val_mask = (actors >= 19) & (actors <= 20)
    test_mask = actors >= 21

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    print("=== Actor-wise split (fixed) ===")
    print("Train actors:", sorted(set(actors[train_mask])))
    print("Val actors  :", sorted(set(actors[val_mask])))
    print("Test actors :", sorted(set(actors[test_mask])))
    print("Train size  :", len(y_train))
    print("Val size    :", len(y_val))
    print("Test size   :", len(y_test))

    # Sample weights for imbalance (train only)
    classes = np.arange(len(LABELS))
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    cw_map = {c: w for c, w in zip(classes, cw)}
    sample_weight = np.array([cw_map[c] for c in y_train], dtype=np.float32)

    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("select", SelectKBest(score_func=f_classif, k=60)),
            ("xgb", XGBClassifier(
                n_estimators=600,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                reg_alpha=0.0,
                min_child_weight=2,
                gamma=0.0,
                objective="multi:softprob",
                num_class=len(LABELS),
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=42,
                n_jobs=-1
            ))
        ]
    )

    print("\nTraining XGBoost...")
    pipe.fit(X_train, y_train, xgb__sample_weight=sample_weight)

    # optional: check val quickly
    print("\nEvaluating on VAL...")
    y_val_pred = pipe.predict(X_val)
    print("VAL Accuracy:", accuracy_score(y_val, y_val_pred))
    print("VAL Macro F1:", f1_score(y_val, y_val_pred, average="macro"))

    print("\nEvaluating on TEST...")
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("\n=== OpenSMILE + XGBoost (fixed split) ===")
    print("TEST Accuracy :", acc)
    print("TEST Macro F1 :", macro_f1)

    print("\nPer-class report (TEST):")
    print(classification_report(y_test, y_pred, target_names=LABELS, digits=3))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    os.makedirs(OUT_DIR, exist_ok=True)
    bundle = {
        "model": pipe,
        "feature_columns": feat_cols,
        "labels": LABELS,
        "label2id": LABEL2ID,
        "id2label": ID2LABEL,
        "feature_csv": FEATURE_CSV,
        "split": "train actors 1-18, val actors 19-20, test actors 21-24",
        "algo": "xgboost"
    }
    out_path = os.path.join(OUT_DIR, "opensmile_xgb_actor_split_18_20.joblib")
    joblib.dump(bundle, out_path)
    print(f"\nSaved model bundle to: {out_path}")


if __name__ == "__main__":
    main()
