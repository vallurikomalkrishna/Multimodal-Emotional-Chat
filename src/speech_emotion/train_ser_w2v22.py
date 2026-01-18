# src/speech_emotion/train_ser_w2v22.py
import os
# Silence warnings BEFORE importing transformers
os.environ.setdefault("PYTHONWARNINGS", "ignore:::transformers.configuration_utils")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module=r".*transformers\.configuration_utils.*")

import re
import inspect
from collections import Counter

import numpy as np
import pandas as pd
import evaluate
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, Audio
from sklearn.model_selection import GroupShuffleSplit
from transformers import (
    AutoProcessor,
    TrainingArguments,
    Trainer,
    set_seed,
    Wav2Vec2Model,
)
from transformers.trainer_callback import EarlyStoppingCallback, TrainerCallback
import librosa  # pip install librosa soundfile


# ---------- callback: unfreeze feature encoder after warmup ----------
class UnfreezeAfterWarmup(TrainerCallback):
    def __init__(self, unfreeze_at_ratio: float = 0.1):
        self.ratio = float(unfreeze_at_ratio)
        self.did_unfreeze = False

    def on_step_begin(self, args, state, control, **kwargs):
        if self.did_unfreeze:
            return control
        total_steps = state.max_steps if state.max_steps not in (None, 0) else None
        if total_steps is None:
            return control
        progressed = state.global_step / max(total_steps, 1)
        if progressed >= self.ratio:
            model = kwargs.get("model", None)
            if model is not None and hasattr(model, "wav2vec2"):
                for p in model.wav2vec2.feature_extractor.parameters():
                    p.requires_grad = True
            self.did_unfreeze = True
        return control


# ---------- Attention pooling head ----------
class AttnPoolHead(nn.Module):
    """
    Learnable attention pooling over time: weights = softmax(tanh(W*h) · v)
    h: [B, T, H] -> pooled: [B, H]
    """
    def __init__(self, hidden_size: int, attn_size: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(hidden_size, attn_size)
        self.v = nn.Linear(attn_size, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask=None):
        scores = self.v(torch.tanh(self.proj(hidden_states)))  # [B, T, 1]
        if attention_mask is not None:
            mask = (attention_mask == 0).unsqueeze(-1)  # True at pads
            scores = scores.masked_fill(mask, -1e9)
        weights = torch.softmax(scores, dim=1)  # [B, T, 1]
        pooled = (hidden_states * weights).sum(dim=1)  # [B, H]
        return self.dropout(pooled)


# ---------- Custom model: Wav2Vec2 base + attention pooling classifier ----------
class Wav2Vec2AttnClassifier(nn.Module):
    def __init__(self, base_name: str, num_labels: int, id2label=None, label2id=None, dropout: float = 0.1):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(base_name)
        hidden = self.wav2vec2.config.hidden_size
        self.attn = AttnPoolHead(hidden, attn_size=128, dropout=dropout)
        self.projector = nn.Linear(hidden, hidden)
        self.activation = nn.Tanh()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)
        self.num_labels = num_labels
        self.id2label = id2label
        self.label2id = label2id

        # start with feature extractor frozen; will unfreeze via callback later
        for p in self.wav2vec2.feature_extractor.parameters():
            p.requires_grad = False

    def forward(self, input_values, attention_mask=None, labels=None):
        out = self.wav2vec2(input_values=input_values, attention_mask=attention_mask)
        hs = out.last_hidden_state  # [B, T, H]
        pooled = self.attn(hs, attention_mask=attention_mask)  # [B, H]
        x = self.projector(pooled)
        x = self.activation(x)
        x = self.dropout(x)
        logits = self.classifier(x)
        # return dict so HF Trainer always finds logits
        return {"logits": logits}


# ---------- Trainer subclass: weighted loss + WeightedRandomSampler ----------
class WeightedLossTrainerV2(Trainer):
    def __init__(self, label_counts=None, train_labels=None, **kwargs):
        super().__init__(**kwargs)
        self.label_counts = label_counts or None
        self.train_labels = train_labels
        if self.label_counts is not None:
            total = sum(self.label_counts.values())
            num_labels = len(self.label_counts)
            freqs = torch.tensor([self.label_counts[i] for i in range(num_labels)], dtype=torch.float)
            freqs = torch.clamp(freqs, min=1.0)
            weights = total / (num_labels * freqs)   # inverse frequency
            self.class_weights = weights
        else:
            self.class_weights = None

    def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        # Accept tuple, dict-like, or plain tensor
        if isinstance(outputs, tuple):
            logits = outputs[0]
        elif isinstance(outputs, dict):
            logits = outputs.get("logits", None)
            if logits is None and "predictions" in outputs:
                logits = outputs["predictions"]
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs  # assume it's already the tensor

        # Label smoothing for stability / better generalization
        smoothing = 0.05
        if self.class_weights is None:
            loss = F.cross_entropy(logits, labels, label_smoothing=smoothing)
        else:
            loss = F.cross_entropy(
                logits, labels,
                weight=self.class_weights.to(logits.device),
                label_smoothing=smoothing
            )

        return (loss, {"logits": logits}) if return_outputs else loss

    def training_step(self, model, inputs, *args, **kwargs):
        model.train()
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, *args, **kwargs)
        if self.args.gradient_accumulation_steps > 1:
            loss = loss / self.args.gradient_accumulation_steps
        self.accelerator.backward(loss)
        return loss.detach()

    def get_train_dataloader(self):
        # Use WeightedRandomSampler for balanced sampling
        if self.train_labels is not None:
            label_tensor = torch.tensor(self.train_labels, dtype=torch.long)
            num_labels = int(label_tensor.max().item()) + 1
            label_counts = torch.bincount(label_tensor, minlength=num_labels)
            inv_freq = 1.0 / torch.clamp(label_counts.float(), min=1.0)
            sample_weights = inv_freq[label_tensor]
            sampler = torch.utils.data.WeightedRandomSampler(
                weights=sample_weights.double(),
                num_samples=len(sample_weights),
                replacement=True,
            )
            return torch.utils.data.DataLoader(
                self.train_dataset,
                batch_size=self.args.train_batch_size,
                sampler=sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
                persistent_workers=self.args.dataloader_persistent_workers,
            )
        return super().get_train_dataloader()


# ---------- Audio utils: hygiene + fixed length crop/pad + augment ----------
def rms_normalize(y, target_dbfs=-23.0, eps=1e-9):
    """Normalize per-utterance RMS to target dBFS."""
    rms = np.sqrt(np.mean(y**2) + eps)
    current_db = 20.0 * np.log10(rms + eps)
    gain_db = target_dbfs - current_db
    return y * (10.0 ** (gain_db / 20.0))

def vad_trim(y, top_db=25):
    """Trim leading/trailing silence using librosa VAD-like trim."""
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt if len(yt) > 0 else y

def fix_length(y, target_len, mode="random"):
    """Crop/pad to fixed length. mode ∈ {'random','center'}."""
    n = len(y)
    if n == target_len:
        return y
    if n > target_len:
        if mode == "center":
            start = max(0, (n - target_len) // 2)
        else:
            start = np.random.randint(0, n - target_len + 1)
        return y[start:start + target_len]
    pad = target_len - n
    if mode == "center":
        left = pad // 2
    else:
        left = np.random.randint(0, pad + 1)
    right = pad - left
    return np.pad(y, (left, right), mode="constant")

def maybe_augment(y, sr, enable=True):
    if not enable:
        return y
    # small gain jitter
    if np.random.rand() < 0.25:
        gain_db = np.random.uniform(-3.0, 3.0)
        y = y * (10.0 ** (gain_db / 20.0))
    # light noise
    if np.random.rand() < 0.25:
        noise = np.random.randn(len(y))
        noise = noise / (np.max(np.abs(noise)) + 1e-9)
        snr_db = np.random.uniform(20.0, 30.0)
        sig_power = np.mean(y ** 2) + 1e-9
        noise_power = sig_power / (10 ** (snr_db / 10))
        y = y + np.sqrt(noise_power) * noise
    # small time-stretch
    if np.random.rand() < 0.15:
        rate = np.random.uniform(0.92, 1.08)
        y = librosa.effects.time_stretch(y, rate=rate)
    # tiny pitch shift
    if np.random.rand() < 0.10:
        steps = np.random.uniform(-1.0, 1.0)
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=steps)
    return y


def main():
    # ----------------------- Config -----------------------
    MODEL_NAME = "facebook/wav2vec2-base"
    TARGET_SR = 16000
    LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
    CSV_PATH = "data/ravdess/index.csv"   # expects columns: path,label
    OUTPUT_DIR = "models/speech_emotion"
    SAVE_DIR = os.path.join(OUTPUT_DIR, "w2v2_attnpool")
    SEED = 42

    # Training knobs
    LEARNING_RATE = 1e-5               # lowered LR
    NUM_EPOCHS = 15
    PER_DEVICE_TRAIN_BS = 1
    PER_DEVICE_EVAL_BS = 8             # larger eval BS for stability
    GRAD_ACCUM_STEPS = 16

    MAX_TRAIN_STEPS = None
    MAX_DURATION_S = 5.0
    MAX_SAMPLES = int(TARGET_SR * MAX_DURATION_S)
    ENABLE_AUG = True
    SMOKE_TEST = False

    UNFREEZE_AT_RATIO = 0.1  # unfreeze feature extractor after 10% steps

    # ----------------------- Setup -----------------------
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    id2label = {i: l for i, l in enumerate(LABELS)}
    label2id = {l: i for i, l in enumerate(LABELS)}

    # ----------------------- Load CSV & SPEAKER-INDEPENDENT split -----------------------
    df = pd.read_csv(CSV_PATH)
    if not {"path", "label"} <= set(df.columns):
        raise ValueError("CSV must have 'path' and 'label' columns")

    def extract_actor(p):
        m = re.search(r"Actor_(\d+)", str(p))
        return m.group(0) if m else "Actor_UNKNOWN"

    df["group"] = df["path"].apply(extract_actor)
    df["y"] = df["label"].map(label2id)

    if df["y"].isna().any():
        unknown = sorted(df.loc[df["y"].isna(), "label"].unique().tolist())
        raise ValueError(f"Found unknown labels in CSV that are not in LABELS: {unknown}")

    groups = df["group"].values
    X = df.index.values
    y = df["y"].values.astype(int)

    # 80/10/10 by speaker (groups)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, temp_idx = next(gss.split(X, y, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    val_idx, test_idx = next(gss2.split(X[temp_idx], y[temp_idx], groups=groups[temp_idx]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[temp_idx[val_idx]].reset_index(drop=True)
    test_df = df.iloc[temp_idx[test_idx]].reset_index(drop=True)

    print("Speaker-independent split sizes:", len(train_df), len(val_df), len(test_df))

    def to_hf(dframe: pd.DataFrame) -> Dataset:
        return Dataset.from_dict({
            "audio": dframe["path"].tolist(),
            "label": dframe["y"].astype(int).tolist(),
        })

    ds = DatasetDict(train=to_hf(train_df), validation=to_hf(val_df), test=to_hf(test_df))
    ds = ds.cast_column("audio", Audio(decode=False))  # keep file paths

    # ----------------------- Processor & preprocessing -----------------------
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    def preprocess_train(example):
        path = example["audio"]["path"] if isinstance(example["audio"], dict) else example["audio"]
        y, _ = librosa.load(path, sr=TARGET_SR, mono=True)
        # Hygiene first
        y = vad_trim(y, top_db=25)
        y = rms_normalize(y, target_dbfs=-23.0)
        # Light augmentation
        if ENABLE_AUG:
            y = maybe_augment(y, sr=TARGET_SR, enable=True)
        # Random crop for train
        y = fix_length(y, target_len=MAX_SAMPLES, mode="random")
        proc = processor(y, sampling_rate=TARGET_SR, return_tensors="pt", padding=False)
        return {"input_values": proc["input_values"][0], "labels": int(example["label"])}

    def preprocess_eval(example):
        path = example["audio"]["path"] if isinstance(example["audio"], dict) else example["audio"]
        y, _ = librosa.load(path, sr=TARGET_SR, mono=True)
        # Hygiene only (no aug)
        y = vad_trim(y, top_db=25)
        y = rms_normalize(y, target_dbfs=-23.0)
        # Deterministic center crop/pad for val/test
        y = fix_length(y, target_len=MAX_SAMPLES, mode="center")
        proc = processor(y, sampling_rate=TARGET_SR, return_tensors="pt", padding=False)
        return {"input_values": proc["input_values"][0], "labels": int(example["label"])}

    ds["train"] = ds["train"].map(preprocess_train, remove_columns=["audio", "label"])
    ds["validation"] = ds["validation"].map(preprocess_eval, remove_columns=["audio", "label"])
    ds["test"] = ds["test"].map(preprocess_eval, remove_columns=["audio", "label"])

    if SMOKE_TEST:
        ds["train"] = ds["train"].select(range(min(200, len(ds["train"]))))
        ds["validation"] = ds["validation"].select(range(min(80, len(ds["validation"]))))

        ds["test"] = ds["test"].select(range(min(80, len(ds["test"]))))

    # ----------------------- Label sanity & auto-normalize (off-by-one guard) -----------------------
    def _scan_labels(split):
        arr = np.array(ds[split]["labels"], dtype=int)
        return arr.min() if len(arr) else None, arr.max() if len(arr) else None

    min_tr, max_tr = _scan_labels("train")
    min_va, max_va = _scan_labels("validation")
    min_te, max_te = _scan_labels("test")
    print(f"Label ranges — train: [{min_tr}, {max_tr}]  val: [{min_va}, {max_va}]  test: [{min_te}, {max_te}]")

    # If everything looks like 1..N, shift to 0..N-1
    expected_max = len(LABELS)
    if min_tr == 1 and max_tr == expected_max and min_va in (1, None) and min_te in (1, None):
        print("⚠️ Detected labels appear to be 1..N. Auto-normalizing to 0..N-1.")
        def _minus_one(ex): ex["labels"] = int(ex["labels"]) - 1; return ex
        ds["train"] = ds["train"].map(_minus_one)
        ds["validation"] = ds["validation"].map(_minus_one)
        ds["test"] = ds["test"].map(_minus_one)
        min_tr, max_tr = _scan_labels("train")
        print(f"New train label range: [{min_tr}, {max_tr}]")

    # ----------------------- Model -----------------------
    model = Wav2Vec2AttnClassifier(
        base_name=MODEL_NAME,
        num_labels=len(LABELS),
        id2label={i: lbl for i, lbl in enumerate(LABELS)},
        label2id={lbl: i for i, lbl in enumerate(LABELS)},
        dropout=0.15,   # slightly higher dropout for regularization
    )
    if hasattr(model, "wav2vec2") and hasattr(model.wav2vec2, "config"):
        model.wav2vec2.config.gradient_checkpointing = False

    # ----------------------- Metrics -----------------------
    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")

    def _to_numpy(x):
        if isinstance(x, np.ndarray):
            return x
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def compute_metrics(p):
        logits = p.predictions
        # Robustly extract logits (dict / tuple / tensor)
        if isinstance(logits, dict):
            logits = logits.get("logits", logits.get("predictions", None))
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        logits = _to_numpy(logits)
        if logits.ndim == 1:
            logits = logits.reshape(-1, len(LABELS))
        preds = np.argmax(logits, axis=-1)

        labels = _to_numpy(p.label_ids).astype(int)
        # Drop ignored labels if any slipped in
        mask = labels != -100
        if mask.sum() == 0:
            return {"accuracy": 0.0, "macro_f1": 0.0}
        labels = labels[mask]
        preds = preds[mask]

        acc = metric_acc.compute(predictions=preds, references=labels)["accuracy"]
        f1 = metric_f1.compute(predictions=preds, references=labels, average="macro")["f1"]
        return {"accuracy": float(acc), "macro_f1": float(f1)}

    def data_collator(features):
        input_values = [f["input_values"] for f in features]
        labels = torch.tensor([int(f["labels"]) for f in features], dtype=torch.long)
        batch = processor.pad({"input_values": input_values}, padding=True, return_tensors="pt")
        batch["labels"] = labels
        return batch

    # ----------------------- Training args -----------------------
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    key = "evaluation_strategy" if "evaluation_strategy" in ta_sig else "eval_strategy"

    args_dict = dict(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BS,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BS,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=0.1,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        logging_strategy="steps",
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",  # <-- match eval key
        greater_is_better=True,
        gradient_checkpointing=False,
        fp16=(device == "cuda"),
        report_to="none",
        dataloader_pin_memory=False,
        dataloader_num_workers=0,          # Windows-safe
        dataloader_persistent_workers=False,
        prediction_loss_only=False,        # <-- keep logits
        max_grad_norm=1.0,                 # <-- gradient clipping
    )
    args_dict[key] = "epoch"
    if MAX_TRAIN_STEPS:
        args_dict["max_steps"] = int(MAX_TRAIN_STEPS)
    args = TrainingArguments(**args_dict)

    # ----------------------- Class weights & sampler -----------------------
    counts = Counter(int(x) for x in ds["train"]["labels"])
    label_counts = {i: counts.get(i, 0) for i in range(len(LABELS))}
    train_labels_list = list(int(x) for x in ds["train"]["labels"])

    # ----------------------- Trainer -----------------------
    trainer = WeightedLossTrainerV2(
        label_counts=label_counts,
        train_labels=train_labels_list,
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        compute_metrics=compute_metrics,
        data_collator=data_collator,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.0),
            UnfreezeAfterWarmup(unfreeze_at_ratio=UNFREEZE_AT_RATIO),
        ],
    )

    # ----------------------- One-batch sanity check (catches label offset / logits shape) -----------------------
    try:
        eval_loader = trainer.get_eval_dataloader()
        batch = next(iter(eval_loader))
        model.eval()
        with torch.no_grad():
            out = model(input_values=batch["input_values"], attention_mask=batch.get("attention_mask", None))
            logits = out["logits"]
            preds = logits.argmax(dim=-1).cpu()
        labels = batch["labels"].cpu()
        any_match = (preds == labels).any().item()
        print(f"Sanity check — any(pred == label) on a small batch? {any_match}")
    except Exception as e:
        print(f"Sanity check skipped due to: {e}")

    # ----------------------- Train -----------------------
    trainer.train()

    # ----------------------- Save & Evaluate -----------------------
    os.makedirs(SAVE_DIR, exist_ok=True)
    trainer.save_model(SAVE_DIR)
    processor.save_pretrained(SAVE_DIR)

    print("Evaluating on test set...")
    test_metrics = trainer.evaluate(ds["test"])
    print(test_metrics)

    # Optional detailed report
    try:
        from sklearn.metrics import classification_report, confusion_matrix
        preds = trainer.predict(ds["test"])
        logits = preds.predictions
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        logits = np.array(logits)
        if logits.ndim == 1:
            logits = logits.reshape(-1, len(LABELS))
        y_true = preds.label_ids
        y_pred = np.argmax(logits, axis=-1)

        target_names = [LABELS[i] for i in range(len(LABELS))]
        print("\nPer-class report:")
        print(classification_report(y_true, y_pred, target_names=target_names, digits=3))
        print("Confusion matrix:")
        print(confusion_matrix(y_true, y_pred))
    except Exception:
        print("Install scikit-learn for per-class report (pip install scikit-learn).")


if __name__ == "__main__":
    main()