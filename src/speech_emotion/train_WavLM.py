import os

os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import warnings
warnings.filterwarnings("ignore")

import inspect
from collections import Counter

import numpy as np
import pandas as pd
import evaluate
import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, Audio

from transformers import (
    TrainingArguments,
    Trainer,
    set_seed,
    WavLMForSequenceClassification,
    Wav2Vec2FeatureExtractor,
)
from transformers.trainer_callback import EarlyStoppingCallback, TrainerCallback

import librosa


# =============================
# Callback: Unfreeze after warmup
# =============================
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
            if model is not None:
                # Works for WavLM
                if hasattr(model, "unfreeze_feature_encoder"):
                    model.unfreeze_feature_encoder()
                elif hasattr(model, "wavlm") and hasattr(model.wavlm, "feature_extractor"):
                    for p in model.wavlm.feature_extractor.parameters():
                        p.requires_grad = True

            self.did_unfreeze = True

        return control


# =============================
# Trainer with weighted loss
# =============================
class WeightedLossTrainer(Trainer):
    def __init__(self, label_counts=None, **kwargs):
        super().__init__(**kwargs)
        self.label_counts = label_counts

        if label_counts:
            total = sum(label_counts.values())
            n = len(label_counts)
            freqs = torch.tensor([label_counts[i] for i in range(n)], dtype=torch.float).clamp(min=1.0)
            self.class_weights = total / (n * freqs)
        else:
            self.class_weights = None

    def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self.class_weights is None:
            loss = F.cross_entropy(logits, labels)
        else:
            loss = F.cross_entropy(logits, labels, weight=self.class_weights.to(logits.device))

        return (loss, outputs) if return_outputs else loss


def main():
    MODEL_NAME = "microsoft/wavlm-base"  # you can try "microsoft/wavlm-base-plus"
    TARGET_SR = 16000

    LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
    CSV_PATH = "data/ravdess/index.csv"
    OUTPUT_DIR = "models/speech_emotion"
    SAVE_DIR = os.path.join(OUTPUT_DIR, "wavlm")
    SEED = 42

    LR = 2e-5
    EPOCHS = 3
    TRAIN_BS = 1
    EVAL_BS = 2
    GRAD_ACCUM = 16

    MAX_DURATION_S = 5.0
    MAX_SAMPLES = int(TARGET_SR * MAX_DURATION_S)

    FREEZE_FEATURE_ENCODER = True
    UNFREEZE_AT_RATIO = 1.0

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    id2label = {i: l for i, l in enumerate(LABELS)}
    label2id = {l: i for i, l in enumerate(LABELS)}

    # =============================
    # Load & split CSV
    # =============================
    df = pd.read_csv(CSV_PATH)
    if not {"path", "label"} <= set(df.columns):
        raise ValueError("CSV must have 'path' and 'label' columns")

    train = df.sample(frac=0.8, random_state=SEED)
    temp = df.drop(train.index)
    val = temp.sample(frac=0.5, random_state=SEED)
    test = temp.drop(val.index)

    def to_hf(dframe: pd.DataFrame) -> Dataset:
        return Dataset.from_dict({
            "audio": dframe["path"].tolist(),
            "label": [label2id[x] for x in dframe["label"].tolist()],
        })

    ds = DatasetDict(train=to_hf(train), validation=to_hf(val), test=to_hf(test))
    ds = ds.cast_column("audio", Audio(decode=False))

    # =============================
    # Feature extractor (NO tokenizer, so no protobuf issues)
    # =============================
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)

    def preprocess(example):
        path = example["audio"]["path"] if isinstance(example["audio"], dict) else example["audio"]
        speech, _ = librosa.load(path, sr=TARGET_SR, mono=True)

        if len(speech) > MAX_SAMPLES:
            speech = speech[:MAX_SAMPLES]

        inputs = feature_extractor(
            speech,
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            padding=False
        )

        return {"input_values": inputs["input_values"][0], "labels": int(example["label"])}

    ds = ds.map(preprocess, remove_columns=["audio", "label"])

    # =============================
    # Model
    # =============================
    model = WavLMForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id
    )

    if FREEZE_FEATURE_ENCODER and hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()

    # =============================
    # Metrics
    # =============================
    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")

    def compute_metrics(p):
        preds = np.argmax(p.predictions, axis=1)
        acc = metric_acc.compute(predictions=preds, references=p.label_ids)["accuracy"]
        f1 = metric_f1.compute(predictions=preds, references=p.label_ids, average="macro")["f1"]
        return {"accuracy": acc, "macro_f1": f1}

    # =============================
    # Data collator
    # =============================
    def data_collator(features):
        input_values = [f["input_values"] for f in features]
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)

        batch = feature_extractor.pad(
            {"input_values": input_values},
            padding=True,
            return_tensors="pt"
        )
        batch["labels"] = labels
        return batch

    # =============================
    # TrainingArguments: support both evaluation_strategy and eval_strategy
    # =============================
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "evaluation_strategy" if "evaluation_strategy" in ta_sig else "eval_strategy"

    args_dict = dict(
        output_dir=OUTPUT_DIR,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=TRAIN_BS,
        per_device_eval_batch_size=EVAL_BS,
        gradient_accumulation_steps=GRAD_ACCUM,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=50,
        fp16=(device == "cuda"),
        report_to="none",
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )
    args_dict[eval_key] = "epoch"  # ✅ works in both versions

    args = TrainingArguments(**args_dict)

    # =============================
    # Weighted loss setup
    # =============================
    counts = Counter(int(x) for x in ds["train"]["labels"])
    label_counts = {i: counts.get(i, 0) for i in range(len(LABELS))}

    trainer = WeightedLossTrainer(
        label_counts=label_counts,
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        compute_metrics=compute_metrics,
        data_collator=data_collator,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=2),
            UnfreezeAfterWarmup(unfreeze_at_ratio=UNFREEZE_AT_RATIO),
        ],
    )

    trainer.train()

    os.makedirs(SAVE_DIR, exist_ok=True)
    trainer.save_model(SAVE_DIR)
    feature_extractor.save_pretrained(SAVE_DIR)

    print("Evaluating on test set...")
    print(trainer.evaluate(ds["test"]))

    # Optional: classification report
    try:
        from sklearn.metrics import classification_report, confusion_matrix
        preds = trainer.predict(ds["test"])
        y_true = preds.label_ids
        y_pred = np.argmax(preds.predictions, axis=1)
        print("\nPer-class report:")
        print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))
        print("Confusion matrix:")
        print(confusion_matrix(y_true, y_pred))
    except Exception:
        print("Install scikit-learn for per-class report: pip install scikit-learn")


if __name__ == "__main__":
    main()
