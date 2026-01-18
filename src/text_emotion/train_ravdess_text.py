import os
import inspect
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import evaluate
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

DATA_PATH = os.path.join("data", "ravdess", "ravdess_text_mapped.csv")
MODEL_NAME = "roberta-base"  # base HF model
SAVE_DIR = os.path.join("models", "text_emotion", "ravdess_roberta")
SEED = 42


def main():
    set_seed(SEED)

    df = pd.read_csv(DATA_PATH)

    # Map labels to ids
    label2id = {l: i for i, l in enumerate(LABELS)}
    id2label = {i: l for l, i in label2id.items()}

    if "mapped_label" not in df.columns or "text" not in df.columns:
        raise ValueError("CSV must contain 'mapped_label' and 'text' columns")

    df["label_id"] = df["mapped_label"].map(label2id)
    if df["label_id"].isna().any():
        print("Found unknown labels:", df.loc[df["label_id"].isna(), "mapped_label"].unique())
        raise ValueError("Some labels in CSV are not in LABELS list.")

    # Stratified train/test
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["mapped_label"],
        random_state=SEED
    )

    # Convert to HF Datasets (no index column)
    train_ds = Dataset.from_pandas(train_df[["text","label_id"]].reset_index(drop=True))
    test_ds  = Dataset.from_pandas(test_df[["text","label_id"]].reset_index(drop=True))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    train_ds = train_ds.map(tokenize, batched=True)
    test_ds  = test_ds.map(tokenize, batched=True)

    # Keep only model inputs + labels
    train_ds = train_ds.remove_columns(["text"])
    test_ds  = test_ds.remove_columns(["text"])

    train_ds = train_ds.rename_column("label_id", "labels")
    test_ds  = test_ds.rename_column("label_id", "labels")

    # IMPORTANT: do NOT call set_format(type="torch") here
    # to avoid NumPy 2.0 / datasets internal np.array(copy=False) issue.
    # Trainer + default collator will convert to torch tensors automatically.

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id
    )

    # Metrics
    acc_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = acc_metric.compute(predictions=preds, references=labels)["accuracy"]
        f1 = f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"]
        return {"accuracy": acc, "macro_f1": f1}

    os.makedirs(SAVE_DIR, exist_ok=True)

    # -------- TrainingArguments compatibility (old/new HF) --------
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "evaluation_strategy" if "evaluation_strategy" in ta_sig else "eval_strategy"
    save_key = "save_strategy" if "save_strategy" in ta_sig else "save_strategy"

    args_dict = dict(
        output_dir=SAVE_DIR,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=5,
        weight_decay=0.01,
        logging_strategy="steps",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=SEED,
        report_to="none",
    )
    args_dict[eval_key] = "epoch"
    args_dict[save_key] = "epoch"

    args = TrainingArguments(**args_dict)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,  # using as validation here
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("Starting training on RAVDESS text...")
    trainer.train()

    print("Evaluating on held-out set...")
    metrics = trainer.evaluate(test_ds)
    print(metrics)

    # Save model + tokenizer
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print("Saved fine-tuned model to:", SAVE_DIR)


if __name__ == "__main__":
    main()
