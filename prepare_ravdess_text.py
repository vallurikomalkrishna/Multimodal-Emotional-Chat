import os
import pandas as pd

INPUT_CSV = r"data\ravdess_text_dataset.csv"
OUTPUT_DIR = r"data\ravdess"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "ravdess_text_mapped.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_CSV)

if not {"filename", "emotion", "transcript"} <= set(df.columns):
    raise ValueError(f"Expected columns filename/emotion/transcript, got: {df.columns.tolist()}")

df = df.rename(columns={
    "transcript": "text",
    "emotion": "mapped_label"
})

df = df[["filename", "mapped_label", "text"]]

df.to_csv(OUTPUT_CSV, index=False)
print("Saved:", OUTPUT_CSV)
print("Label distribution:")
print(df["mapped_label"].value_counts())
