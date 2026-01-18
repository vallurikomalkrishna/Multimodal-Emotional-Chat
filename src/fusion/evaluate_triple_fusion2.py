import os
import re
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, classification_report

from src.text_emotion.speech_to_text_emotion import SpeechToTextEmotion
from src.speech_emotion.infer_audio import AudioEmotion
from src.speech_emotion.infer_opensmile_rf import OpenSmileRFEmotion
from src.fusion.triple_fusion import TripleFusion

LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


def extract_actor_id(path_or_str: str):
    m = re.search(r"Actor_(\d+)", str(path_or_str))
    return int(m.group(1)) if m else None


def to_probs(x) -> np.ndarray:
    if isinstance(x, dict):
        x = x.get("probs", x)
    x = np.asarray(x, dtype=np.float32)
    return x / (x.sum() + 1e-9)


def argmax_label(p: np.ndarray) -> str:
    return LABELS[int(np.argmax(p))]


def gated_predict(p_text, p_os, p_w2v, fusion: TripleFusion, w2v_thresh: float):
    """
    If max(W2V prob) >= threshold -> use W2V only
    else -> use fusion
    """
    p_w2v = to_probs(p_w2v)
    if float(np.max(p_w2v)) >= w2v_thresh:
        return p_w2v, True
    return fusion.fuse(p_text, p_os, p_w2v), False


def run_eval(df_test, stt_text, opensmile, w2v, w_text, w_os, w_w2v, w2v_thresh):
    fusion = TripleFusion(w_text=w_text, w_os=w_os, w_w2v=w_w2v)

    y_true, y_fused, y_gated, y_w2v = [], [], [], []
    w2v_confs = []
    gated_to_w2v = 0

    for i, row in df_test.iterrows():
        true_label = str(row["label"]).strip().lower()
        audio_path = row["path"]

        out_text = stt_text.predict_proba(audio_path)
        p_text = to_probs(out_text)
        p_os = to_probs(opensmile.predict_proba(audio_path))
        p_w2v = to_probs(w2v.predict_proba(audio_path))

        w2v_conf = float(np.max(p_w2v))
        w2v_confs.append(w2v_conf)

        p_fused = fusion.fuse(p_text, p_os, p_w2v)
        p_gate, used_w2v_only = gated_predict(p_text, p_os, p_w2v, fusion, w2v_thresh=w2v_thresh)

        if used_w2v_only:
            gated_to_w2v += 1

        y_true.append(true_label)
        y_w2v.append(argmax_label(p_w2v))
        y_fused.append(argmax_label(p_fused))
        y_gated.append(argmax_label(p_gate))

        if i < 3:
            transcript = out_text.get("transcript") if isinstance(out_text, dict) else ""
            print(f"[{i+1}/{len(df_test)}] {os.path.basename(audio_path)} | true={true_label} | transcript='{transcript}'")

    w2v_confs = np.asarray(w2v_confs, dtype=np.float32)

    return {
        "acc_w2v": accuracy_score(y_true, y_w2v),
        "acc_fused": accuracy_score(y_true, y_fused),
        "acc_gated": accuracy_score(y_true, y_gated),
        "gated_to_w2v": gated_to_w2v,
        "n": len(df_test),
        "conf_min": float(w2v_confs.min()),
        "conf_mean": float(w2v_confs.mean()),
        "conf_max": float(w2v_confs.max()),
        "report_gated": classification_report(y_true, y_gated, labels=LABELS, digits=3),
    }


def main():
    INDEX_CSV = os.path.join("data", "ravdess", "index.csv")

    TEXT_MODEL_DIR = os.path.join("models", "text_emotion", "ravdess_roberta")
    AUDIO_W2V_DIR = os.path.join("models", "speech_emotion", "w2v2")  # change if needed
    OPENSML_RF_DIR = os.path.join("models", "speech_emotion", "opensmile_rf_actor_split")

    if not os.path.exists(INDEX_CSV):
        raise FileNotFoundError(f"Missing: {INDEX_CSV}")

    df = pd.read_csv(INDEX_CSV)
    df["actor_id"] = df["path"].apply(extract_actor_id)

    df_test = df[df["actor_id"].isin([21, 22, 23, 24])].copy()

    N_SAMPLE = 120
    if len(df_test) > N_SAMPLE:
        df_test = df_test.sample(N_SAMPLE, random_state=42).reset_index(drop=True)

    print(f"Using {len(df_test)} samples (actors 21–24)")
    print("Loading models...")

    stt_text = SpeechToTextEmotion(asr_model_name="base", text_model_dir=TEXT_MODEL_DIR)
    w2v = AudioEmotion(AUDIO_W2V_DIR)
    opensmile = OpenSmileRFEmotion(OPENSML_RF_DIR)

    # ✅ BEST weights from your run
    W_TEXT, W_OS, W_W2V = 0.05, 0.35, 0.60
    print(f"\nUsing BEST weights: Text={W_TEXT:.2f}, RF={W_OS:.2f}, W2V={W_W2V:.2f}")

    # ✅ Sweep gating thresholds
    THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    best = None

    for thr in THRESHOLDS:
        print("\n" + "=" * 70)
        print(f"Gating threshold: {thr:.2f}  (use W2V if max_prob >= thr)")
        print("=" * 70)

        res = run_eval(
            df_test=df_test,
            stt_text=stt_text,
            opensmile=opensmile,
            w2v=w2v,
            w_text=W_TEXT,
            w_os=W_OS,
            w_w2v=W_W2V,
            w2v_thresh=thr,
        )

        print(f"W2V acc    : {res['acc_w2v']:.3f}")
        print(f"Fusion acc : {res['acc_fused']:.3f}")
        print(f"Gated acc  : {res['acc_gated']:.3f}")
        print(f"Gated->W2V : {res['gated_to_w2v']}/{res['n']}")
        print(f"W2V conf   : min={res['conf_min']:.3f} mean={res['conf_mean']:.3f} max={res['conf_max']:.3f}")

        if best is None or res["acc_gated"] > best["acc_gated"]:
            best = {"thr": thr, **res}

    print("\n" + "#" * 70)
    print("BEST THRESHOLD (by gated accuracy)")
    print("#" * 70)
    print(f"Threshold   : {best['thr']:.2f}")
    print(f"Gated acc   : {best['acc_gated']:.3f}")
    print(f"Fusion acc  : {best['acc_fused']:.3f}")
    print(f"W2V acc     : {best['acc_w2v']:.3f}")
    print(f"Gated->W2V  : {best['gated_to_w2v']}/{best['n']}")
    print(f"W2V conf    : min={best['conf_min']:.3f} mean={best['conf_mean']:.3f} max={best['conf_max']:.3f}")

    print("\nPer-class report (BEST gated):")
    print(best["report_gated"])


if __name__ == "__main__":
    main()
