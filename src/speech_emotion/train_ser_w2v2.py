import os

os.environ.setdefault("PYTHONWARNINGS", "ignore:::transformers.configuration_utils")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module=r".*transformers\.configuration_utils.*")

import inspect
from collections import Counter

import numpy as np
import pandas as pd
import evaluate
import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, Audio
from transformers import (
    AutoProcessor,
    TrainingArguments,
    Trainer,
    set_seed,
)
from transformers import Wav2Vec2ForSequenceClassification
from transformers.trainer_callback import EarlyStoppingCallback, TrainerCallback
import librosa 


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
                if hasattr(model, "unfreeze_feature_encoder"):
                    model.unfreeze_feature_encoder()
                else:
                    if hasattr(model, "wav2vec2") and hasattr(model.wav2vec2, "feature_extractor"):
                        for p in model.wav2vec2.feature_extractor.parameters():
                            p.requires_grad = True
            self.did_unfreeze = True
        return control


class WeightedLossTrainerV2(Trainer):
    def __init__(self, label_counts=None, **kwargs):
        super().__init__(**kwargs)
        self.label_counts = label_counts or None
        if self.label_counts is not None:
            total = sum(self.label_counts.values())
            num_labels = len(self.label_counts)
            freqs = torch.tensor([self.label_counts[i] for i in range(num_labels)], dtype=torch.float)
            freqs = torch.clamp(freqs, min=1.0)      
            weights = total / (num_labels * freqs)   
            self.class_weights = weights             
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

    def training_step(self, model, inputs, *args, **kwargs):
        model.train()
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, *args, **kwargs)
        if self.args.gradient_accumulation_steps > 1:
            loss = loss / self.args.gradient_accumulation_steps
        self.accelerator.backward(loss)
        return loss.detach()


def main():
    MODEL_NAME = "facebook/wav2vec2-base"
    TARGET_SR = 16000
    LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
    CSV_PATH = "data/ravdess/index.csv"   
    OUTPUT_DIR = "models/speech_emotion"
    SAVE_DIR = os.path.join(OUTPUT_DIR, "w2v2")
    SEED = 42

    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 3
    PER_DEVICE_TRAIN_BS = 1
    PER_DEVICE_EVAL_BS = 2
    GRAD_ACCUM_STEPS = 16

    MAX_TRAIN_STEPS = None  
    MAX_DURATION_S = 5.0
    MAX_SAMPLES = int(TARGET_SR * MAX_DURATION_S)
    SMOKE_TEST = False

    FREEZE_FEATURE_ENCODER = True
    UNFREEZE_AT_RATIO = 0.1  

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    id2label = {i: l for i, l in enumerate(LABELS)}
    label2id = {l: i for i, l in enumerate(LABELS)}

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

    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    def preprocess(example):
        path = example["audio"]["path"] if isinstance(example["audio"], dict) else example["audio"]
        speech, _ = librosa.load(path, sr=TARGET_SR, mono=True)
        if len(speech) > MAX_SAMPLES:
            speech = speech[:MAX_SAMPLES]
        proc = processor(speech, sampling_rate=TARGET_SR, return_tensors="pt", padding=False)
        return {"input_values": proc["input_values"][0], "labels": int(example["label"])}

    ds = ds.map(preprocess, remove_columns=["audio", "label"])

    if SMOKE_TEST:
        ds["train"] = ds["train"].select(range(min(200, len(ds["train"]))))
        ds["validation"] = ds["validation"].select(range(min(80, len(ds["validation"]))))
        ds["test"] = ds["test"].select(range(min(80, len(ds["test"]))))

    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=id2label, label2id=label2id
    )
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        setattr(model.config, "gradient_checkpointing", False)
    if FREEZE_FEATURE_ENCODER:
        model.freeze_feature_encoder()

    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")

    def compute_metrics(p):
        preds = np.argmax(p.predictions, axis=1)
        acc = metric_acc.compute(predictions=preds, references=p.label_ids)["accuracy"]
        f1 = metric_f1.compute(predictions=preds, references=p.label_ids, average="macro")["f1"]
        return {"accuracy": acc, "macro_f1": f1}

    def data_collator(features):
        input_values = [f["input_values"] for f in features]
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        batch = processor.pad({"input_values": input_values}, padding=True, return_tensors="pt")
        batch["labels"] = labels
        return batch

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
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        gradient_checkpointing=False,
        fp16=(device == "cuda"),
        report_to="none",
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        dataloader_persistent_workers=False,
    )
    args_dict[key] = "epoch"
    if MAX_TRAIN_STEPS:
        args_dict["max_steps"] = int(MAX_TRAIN_STEPS)
    args = TrainingArguments(**args_dict)

    counts = Counter(int(x) for x in ds["train"]["labels"])
    label_counts = {i: counts.get(i, 0) for i in range(len(LABELS))}

    trainer = WeightedLossTrainerV2(
        label_counts=label_counts,
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        compute_metrics=compute_metrics,
        data_collator=data_collator,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=2, early_stopping_threshold=0.0),
            UnfreezeAfterWarmup(unfreeze_at_ratio=UNFREEZE_AT_RATIO),
        ],
    )

    trainer.train()

    os.makedirs(SAVE_DIR, exist_ok=True)
    trainer.save_model(SAVE_DIR)
    processor.save_pretrained(SAVE_DIR)

    print("Evaluating on test set...")
    test_metrics = trainer.evaluate(ds["test"])
    print(test_metrics)

    try:
        from sklearn.metrics import classification_report, confusion_matrix
        preds = trainer.predict(ds["test"])
        y_true, y_pred = preds.label_ids, np.argmax(preds.predictions, axis=1)
        print("\nPer-class report:")
        print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))
        print("Confusion matrix:")
        print(confusion_matrix(y_true, y_pred))
    except Exception:
        print("Install scikit-learn for per-class report (pip install scikit-learn).")


if __name__ == "__main__":
    main()
