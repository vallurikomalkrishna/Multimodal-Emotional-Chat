import os
import re
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from src.speech_emotion.infer_audio1 import AudioEmotionWavLM, LABELS, LABELS as ID2LABEL


# -------------------------
# Paths
# -------------------------
AUDIO_ROOT = os.path.join("data", "ravdess")

FEATURE_CSV = os.path.join("data", "ravdess", "ravdess_opensmile_eGeMAPS.csv")

OPENSML_BUNDLE = os.path.join(
    "models", "speech_emotion", "opensmile_xgb_actor_split_18_20", "opensmile_xgb_actor_split_18_20.joblib"
)


WAVLM_DIR = os.path.join("models", "speech_emotion", "wavlm")

OUT_DIR = os.path.join("models", "speech_emotion", "fusion_wavlm_opensmile_actor_split")
OUT_BUNDLE = os.path.join(OUT_DIR, "fusion_alpha.joblib")

CACHE_DIR = os.path.join("cache", "fusion_probs_wavlm")  # wavlm probs cache


# -------------------------
# Helpers
# -------------------------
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


def resolve_wav_path(row) -> str:
    """
    Try to get wav path from CSV. If not present, reconstruct from filename + actor folder.
    """
    if "wav_path" in row and isinstance(row["wav_path"], str) and row["wav_path"].strip():
        return row["wav_path"]

    fn = row["filename"]
    actor_id = int(row["actor_id"])
    candidate = os.path.join(AUDIO_ROOT, f"Actor_{actor_id:02d}", fn)
    return candidate


def safe_cache_name(wav_path: str) -> str:
    return wav_path.replace("\\", "_").replace("/", "_").replace(":", "")


def load_wavlm_probs_cached(wavlm: AudioEmotionWavLM, wav_path: str) -> np.ndarray:
    os.makedirs(CACHE_DIR, exist_ok=True)
    fp = os.path.join(CACHE_DIR, safe_cache_name(wav_path) + ".npy")
    if os.path.exists(fp):
        return np.load(fp)
    p = np.asarray(wavlm.predict_proba(wav_path), dtype=float)
    np.save(fp, p)
    return p


def normalize(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    s = float(p.sum())
    return p / (s + 1e-9)


def fuse_probs(p_wavlm: np.ndarray, p_os: np.ndarray, alpha: float) -> np.ndarray:
    p_wavlm = normalize(p_wavlm)
    p_os = normalize(p_os)
    p = alpha * p_wavlm + (1.0 - alpha) * p_os
    return normalize(p)


def evaluate_probs(y_true_ids: np.ndarray, probs: np.ndarray) -> dict:
    y_pred_ids = np.argmax(probs, axis=1)
    acc = accuracy_score(y_true_ids, y_pred_ids)
    mf1 = f1_score(y_true_ids, y_pred_ids, average="macro")
    return {"accuracy": acc, "macro_f1": mf1, "y_pred_ids": y_pred_ids}


# -------------------------
# Main
# -------------------------
def main():
    # ---- checks
    if not os.path.exists(FEATURE_CSV):
        raise FileNotFoundError(f"Feature CSV not found: {FEATURE_CSV}")
    if not os.path.exists(OPENSML_BUNDLE):
        raise FileNotFoundError(f"OpenSMILE bundle not found: {OPENSML_BUNDLE}")
    if not os.path.exists(WAVLM_DIR):
        raise FileNotFoundError(f"WavLM model dir not found: {WAVLM_DIR}")

    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- load opensmile model bundle
    bundle = joblib.load(OPENSML_BUNDLE)
    opensmile_pipe = bundle["model"]
    feat_cols = bundle["feature_columns"]
    label2id = bundle["label2id"]
    id2label = bundle["id2label"]

    # ---- load feature csv
    df = pd.read_csv(FEATURE_CSV)

    required = {"filename", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Feature CSV must contain columns: {required}. Found: {set(df.columns)}")

    df["label"] = df["label"].astype(str).str.strip().str.lower()

    # actor id
    if "actor_id" not in df.columns:
        df["actor_id"] = df["filename"].apply(extract_actor_id)

    if df["actor_id"].isna().any():
        df["actor_id"] = (
            df["actor_id"]
            .fillna(infer_actor_ids_by_scanning(df))
            .infer_objects(copy=False)
        )

    if df["actor_id"].isna().any():
        missing = df[df["actor_id"].isna()]["filename"].head(10).tolist()
        raise ValueError("Could not infer actor_id for some files:\n" + "\n".join(missing))

    df["actor_id"] = df["actor_id"].astype(int)

    # wav path
    df["wav_path"] = df.apply(resolve_wav_path, axis=1)

    # build X for opensmile pipeline
    for c in feat_cols:
        if c not in df.columns:
            raise ValueError(f"Feature column missing from CSV: {c}")
    X_all = df[feat_cols].values

    # y ids
    y_all = df["label"].map(label2id).astype(int).values
    actors = df["actor_id"].values

    # ---- actor splits for fusion weight tuning
    train_mask = actors <= 18
    val_mask = (actors >= 19) & (actors <= 20)
    test_mask = actors >= 21

    print("=== Fusion Actor Split ===")
    print("Train actors:", sorted(set(actors[train_mask])))
    print("Val actors  :", sorted(set(actors[val_mask])))
    print("Test actors :", sorted(set(actors[test_mask])))
    print("Train size  :", int(train_mask.sum()))
    print("Val size    :", int(val_mask.sum()))
    print("Test size   :", int(test_mask.sum()))

    # ---- compute OpenSMILE probs quickly (pipeline)
    print("\n[INFO] Computing OpenSMILE probabilities...")
    p_os_all = opensmile_pipe.predict_proba(X_all)  # (N, 8)

    # ---- compute WavLM probs only for val+test to save time
    wavlm = AudioEmotionWavLM(model_dir=WAVLM_DIR)

    def get_wavlm_probs_for_mask(mask: np.ndarray) -> np.ndarray:
        idxs = np.where(mask)[0]
        probs = np.zeros((len(idxs), len(LABELS)), dtype=float)

        print(f"[INFO] Computing WavLM probs for {len(idxs)} files (cached)...")
        for j, i in enumerate(idxs, start=1):
            wav_path = df.iloc[i]["wav_path"]
            if not os.path.exists(wav_path):
                raise FileNotFoundError(f"WAV not found: {wav_path}")
            probs[j - 1] = load_wavlm_probs_cached(wavlm, wav_path)
            if j % 25 == 0:
                print(f"  done {j}/{len(idxs)}")
        return probs, idxs

    p_wavlm_val, idx_val = get_wavlm_probs_for_mask(val_mask)
    p_wavlm_test, idx_test = get_wavlm_probs_for_mask(test_mask)

    y_val = y_all[idx_val]
    y_test = y_all[idx_test]

    p_os_val = p_os_all[idx_val]
    p_os_test = p_os_all[idx_test]

    # ---- grid search alpha on VAL
    alphas = [round(a, 2) for a in np.linspace(0, 1, 21)]  # 0.00..1.00 step 0.05
    best = {"alpha": None, "macro_f1": -1, "accuracy": -1}

    print("\n[INFO] Searching best fusion weight alpha on VAL...")
    for alpha in alphas:
        fused_val = np.vstack([fuse_probs(p_wavlm_val[k], p_os_val[k], alpha) for k in range(len(y_val))])
        metrics = evaluate_probs(y_val, fused_val)
        if metrics["macro_f1"] > best["macro_f1"]:
            best = {"alpha": alpha, "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"]}

    print("\n=== BEST ALPHA (VAL) ===")
    print(f"alpha   : {best['alpha']}")
    print(f"acc     : {best['accuracy']:.4f}")
    print(f"macro_f1: {best['macro_f1']:.4f}")

    # ---- evaluate on TEST with best alpha
    alpha = best["alpha"]
    fused_test = np.vstack([fuse_probs(p_wavlm_test[k], p_os_test[k], alpha) for k in range(len(y_test))])
    test_metrics = evaluate_probs(y_test, fused_test)

    print("\n=== FUSION (TEST) ===")
    print(f"alpha   : {alpha}")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Macro-F1: {test_metrics['macro_f1']:.4f}")

    # report + confusion matrix
    y_pred_test = test_metrics["y_pred_ids"]
    print("\nPer-class report (TEST):")
    print(classification_report(y_test, y_pred_test, target_names=[id2label[i] for i in range(len(LABELS))], digits=3))

    cm = confusion_matrix(y_test, y_pred_test)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    # ---- save fusion bundle
    fusion_bundle = {
        "type": "weighted_average_fusion",
        "alpha": float(alpha),
        "labels": LABELS,
        "label2id": label2id,
        "id2label": id2label,
        "wavlm_dir": WAVLM_DIR,
        "opensmile_bundle": OPENSML_BUNDLE,
        "feature_csv": FEATURE_CSV,
        "actor_split": {
            "train": "actors 1-18",
            "val": "actors 19-20",
            "test": "actors 21-24"
        },
        "val_best": best,
        "test_metrics": {
            "accuracy": float(test_metrics["accuracy"]),
            "macro_f1": float(test_metrics["macro_f1"]),
        }
    }

    joblib.dump(fusion_bundle, OUT_BUNDLE)
    with open(os.path.join(OUT_DIR, "fusion_report.json"), "w", encoding="utf-8") as f:
        json.dump(fusion_bundle, f, indent=2)

    print(f"\nSaved fusion bundle to: {OUT_BUNDLE}")
    print(f"Saved fusion report to: {os.path.join(OUT_DIR, 'fusion_report.json')}")


if __name__ == "__main__":
    main()
