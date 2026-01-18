import os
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
import librosa  


class StagedUnfreeze(TrainerCallback):
    def __init__(self, unfreeze_fe_ratio: float = 0.10, unfreeze_enc_ratio: float = 0.30, top_k_layers: int = 4):
        self.fe_ratio = float(unfreeze_fe_ratio)
        self.enc_ratio = float(unfreeze_enc_ratio)
        self.top_k = int(top_k_layers)
        self.fe_done = False
        self.enc_done = False

    def on_step_begin(self, args, state, control, **kwargs):
        total_steps = state.max_steps if state.max_steps not in (None, 0) else None
        if total_steps is None:
            return control
        progressed = state.global_step / max(total_steps, 1)
        model = kwargs.get("model", None)
        if model is None or not hasattr(model, "wav2vec2"):
            return control

        if (not self.fe_done) and progressed >= self.fe_ratio:
            for p in model.wav2vec2.feature_extractor.parameters():
                p.requires_grad = True
            self.fe_done = True

        if (not self.enc_done) and progressed >= self.enc_ratio:
            enc = getattr(model.wav2vec2, "encoder", None)
            if enc is not None and hasattr(enc, "layers"):
                for layer in enc.layers[-self.top_k:]:
                    for p in layer.parameters():
                        p.requires_grad = True
            self.enc_done = True
        return control


class AttnPoolHead(nn.Module):
    def __init__(self, hidden_size: int, attn_size: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(hidden_size, attn_size)
        self.v = nn.Linear(attn_size, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask=None):
        scores = self.v(torch.tanh(self.proj(hidden_states)))
        if attention_mask is not None:
            mask = (attention_mask == 0).unsqueeze(-1)
            scores = scores.masked_fill(mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = (hidden_states * weights).sum(dim=1)
        return self.dropout(pooled)


class MeanStdPool(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask=None):
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
            mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
            masked = hidden_states * mask
            mean = masked.sum(dim=1) / lengths
            var = (mask * (hidden_states - mean.unsqueeze(1))**2).sum(dim=1) / lengths
            std = torch.sqrt(var + 1e-5)
        else:
            mean = hidden_states.mean(dim=1)
            std = hidden_states.std(dim=1)
        return self.dropout(torch.cat([mean, std], dim=-1))


class Wav2Vec2HybridPoolClassifier(nn.Module):
    def __init__(self, base_name: str, num_labels: int, id2label=None, label2id=None, dropout: float = 0.2):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(base_name)
        hidden = self.wav2vec2.config.hidden_size
        self.attn = AttnPoolHead(hidden, attn_size=128, dropout=dropout)
        self.meanstd = MeanStdPool(dropout=dropout)
        fused_in = hidden + 2 * hidden
        self.projector = nn.Sequential(
            nn.Linear(fused_in, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden, num_labels)
        self.num_labels = num_labels
        self.id2label = id2label
        self.label2id = label2id
        for p in self.wav2vec2.parameters():
            p.requires_grad = False
        if hasattr(self.wav2vec2, "encoder") and hasattr(self.wav2vec2.encoder, "layer_norm"):
            for p in self.wav2vec2.encoder.layer_norm.parameters():
                p.requires_grad = True

    def forward(self, input_values, attention_mask=None, labels=None):
        out = self.wav2vec2(input_values=input_values, attention_mask=attention_mask)
        hs = out.last_hidden_state
        a = self.attn(hs, attention_mask=attention_mask)
        ms = self.meanstd(hs, attention_mask=attention_mask)
        x = torch.cat([a, ms], dim=-1)
        x = self.projector(x)
        logits = self.classifier(x)
        return {"logits": logits}


class FocalLossWithLogits(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.reduction = reduction

    def forward(self, logits, target):
        if target.dtype in (torch.long, torch.int64):
            ce = F.cross_entropy(logits, target, reduction="none", weight=self.alpha)
            pt = torch.exp(-ce)
            loss = (1 - pt) ** self.gamma * ce
        else:
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            mod = (1.0 - probs) ** self.gamma
            if self.alpha is not None:
                mod = mod * self.alpha.unsqueeze(0)
            loss = -(target * mod * log_probs).sum(dim=-1)
        return loss.mean()


class RobustTrainer(Trainer):
    def __init__(self, label_counts=None, use_focal=True, gamma=2.0, label_smoothing=0.1, **kwargs):
        super().__init__(**kwargs)
        self.label_counts = label_counts or None
        self.use_focal = bool(use_focal)
        self.label_smoothing = float(label_smoothing)

        if self.label_counts is not None:
            total = sum(self.label_counts.values())
            num_labels = len(self.label_counts)
            freqs = torch.tensor([self.label_counts[i] for i in range(num_labels)], dtype=torch.float)
            freqs = torch.clamp(freqs, min=1.0)
            self.class_weights = total / (num_labels * freqs)
        else:
            self.class_weights = None

        if self.use_focal:
            alpha = self.class_weights if self.class_weights is not None else None
            self.focal = FocalLossWithLogits(gamma=gamma, alpha=alpha)

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs["logits"]

        hard_labels = labels
        if labels.dtype not in (torch.long, torch.int64):
            hard_labels = labels.argmax(dim=-1)

        if self.use_focal:
            loss = self.focal(logits, labels)
            if self.label_smoothing > 0 and hard_labels.dtype in (torch.long, torch.int64):
                with torch.no_grad():
                    num_classes = logits.size(-1)
                    ls = F.one_hot(hard_labels, num_classes=num_classes).float()
                    ls = (1 - self.label_smoothing) * ls + self.label_smoothing / num_classes
                loss_ce = -(ls * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                loss = 0.7 * loss + 0.3 * loss_ce
        else:
            loss = F.cross_entropy(
                logits,
                hard_labels,
                weight=(self.class_weights.to(logits.device) if self.class_weights is not None else None),
                label_smoothing=self.label_smoothing,
            )

        return (loss, {"logits": logits}) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        if "labels" in inputs and isinstance(inputs["labels"], torch.Tensor) and inputs["labels"].dim() > 1:
            inputs = dict(inputs)
            inputs["labels"] = inputs["labels"].argmax(dim=-1)
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)


def rms_normalize(y, target_dbfs=-23.0, eps=1e-9):
    rms = np.sqrt(np.mean(y**2) + eps)
    current_db = 20.0 * np.log10(rms + eps)
    gain_db = target_dbfs - current_db
    return y * (10.0 ** (gain_db / 20.0))


def vad_trim(y, top_db=25):
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt if len(yt) > 0 else y


def time_shift(y, max_frac=0.08):
    n = len(y)
    shift = int(np.random.uniform(-max_frac, max_frac) * n)
    return np.roll(y, shift)


def simple_bandpass(y, sr, low=100, high=7000):
    Y = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    mask = (freqs >= low) & (freqs <= high)
    Y = Y * mask
    return np.fft.irfft(Y, n=len(y))


def tiny_reverb(y, sr, decay=0.25, wet=0.1):
    ir_len = int(0.12 * sr)
    t = np.linspace(0, 1, ir_len)
    ir = (np.exp(-t / max(decay, 1e-3))).astype(np.float32)
    ir /= np.sqrt((ir**2).sum() + 1e-8)
    out = np.convolve(y, ir, mode="full")[:len(y)]
    return (1 - wet) * y + wet * out


def fix_length(y, target_len, mode="random"):
    n = len(y)
    if n == target_len:
        return y
    if n > target_len:
        start = max(0, (n - target_len) // 2) if mode == "center" else np.random.randint(0, n - target_len + 1)
        return y[start:start + target_len]
    pad = target_len - n
    left = pad // 2 if mode == "center" else np.random.randint(0, pad + 1)
    right = pad - left
    return np.pad(y, (left, right), mode="constant")


def maybe_augment(y, sr, enable=True):
    if not enable:
        return y
    if np.random.rand() < 0.25:
        gain_db = np.random.uniform(-3.0, 3.0)
        y = y * (10.0 ** (gain_db / 20.0))
    if np.random.rand() < 0.25:
        noise = np.random.randn(len(y))
        noise /= (np.max(np.abs(noise)) + 1e-9)
        snr_db = np.random.uniform(20.0, 30.0)
        sig_power = np.mean(y ** 2) + 1e-9
        noise_power = sig_power / (10 ** (snr_db / 10))
        y = y + np.sqrt(noise_power) * noise
    if np.random.rand() < 0.20:
        y = time_shift(y, max_frac=0.08)
    if np.random.rand() < 0.15:
        rate = np.random.uniform(0.93, 1.07)
        y = librosa.effects.time_stretch(y, rate=rate)
    if np.random.rand() < 0.12:
        steps = np.random.uniform(-1.0, 1.0)
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=steps)
    if np.random.rand() < 0.15:
        y = simple_bandpass(y, sr, low=80, high=7500)
    if np.random.rand() < 0.10:
        y = tiny_reverb(y, sr, decay=0.22, wet=0.12)
    return y


def main():
    MODEL_NAME = "facebook/wav2vec2-base"
    TARGET_SR = 16000
    LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
    CSV_PATH = "data/ravdess/index.csv"
    OUTPUT_DIR = "models/speech_emotion"
    SAVE_DIR = os.path.join(OUTPUT_DIR, "w2v2_hybridpool")
    SEED = 42

    LEARNING_RATE = 8e-6
    NUM_EPOCHS = 15
    PER_DEVICE_TRAIN_BS = 1
    PER_DEVICE_EVAL_BS = 8
    GRAD_ACCUM_STEPS = 16

    MAX_TRAIN_STEPS = None
    MAX_DURATION_S = 5.0
    MAX_SAMPLES = int(TARGET_SR * MAX_DURATION_S)
    ENABLE_AUG = True

    ENABLE_MIXUP = False
    MIXUP_PROB = 0.35
    MIXUP_ALPHA = 0.3

    USE_FOCAL = True
    FOCAL_GAMMA = 2.0
    LABEL_SMOOTH = 0.10

    SMOKE_TEST = False
    UNFREEZE_FE_AT = 0.10
    UNFREEZE_ENC_AT = 0.30
    UNFREEZE_TOP_K = 4

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    id2label = {i: l for i, l in enumerate(LABELS)}
    label2id = {l: i for i, l in enumerate(LABELS)}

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
    ds = ds.cast_column("audio", Audio(decode=False))

    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    def preprocess_train(example):
        path = example["audio"]["path"] if isinstance(example["audio"], dict) else example["audio"]
        y, _ = librosa.load(path, sr=TARGET_SR, mono=True)
        y = vad_trim(y, top_db=25)
        y = rms_normalize(y, target_dbfs=-23.0)
        if ENABLE_AUG:
            y = maybe_augment(y, sr=TARGET_SR, enable=True)
        y = fix_length(y, target_len=MAX_SAMPLES, mode="random")
        proc = processor(y, sampling_rate=TARGET_SR, return_tensors="pt", padding=False)
        return {"input_values": proc["input_values"][0], "labels": int(example["label"])}

    def preprocess_eval(example):
        path = example["audio"]["path"] if isinstance(example["audio"], dict) else example["audio"]
        y, _ = librosa.load(path, sr=TARGET_SR, mono=True)
        y = vad_trim(y, top_db=25)
        y = rms_normalize(y, target_dbfs=-23.0)
        y = fix_length(y, target_len=MAX_SAMPLES, mode="center")
        proc = processor(y, sampling_rate=TARGET_SR, return_tensors="pt", padding=False)
        return {"input_values": proc["input_values"][0], "labels": int(example["label"])}

    ds["train"] = ds["train"].map(preprocess_train, remove_columns=["audio", "label"])
    ds["validation"] = ds["validation"].map(preprocess_eval, remove_columns=["audio", "label"])
    ds["test"] = ds["test"].map(preprocess_eval, remove_columns=["audio", "label"])

    model = Wav2Vec2HybridPoolClassifier(
        base_name=MODEL_NAME,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
        dropout=0.2,
    )

    trainer = RobustTrainer(
        model=model,
        args=TrainingArguments(output_dir=OUTPUT_DIR),
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    trainer.train()

    os.makedirs(SAVE_DIR, exist_ok=True)
    trainer.save_model(SAVE_DIR)
    processor.save_pretrained(SAVE_DIR)


if __name__ == "__main__":
    main()

