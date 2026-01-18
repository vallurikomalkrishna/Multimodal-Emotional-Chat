import os
import pandas as pd
import opensmile

# Project root: .../chatbot4
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

INDEX_CSV = os.path.join(ROOT, "data", "ravdess", "index.csv")
OUT_CSV   = os.path.join(ROOT, "data", "ravdess", "ravdess_opensmile_eGeMAPS.csv")


def main():
    if not os.path.isfile(INDEX_CSV):
        raise FileNotFoundError(f"Index CSV not found: {INDEX_CSV}")

    df = pd.read_csv(INDEX_CSV)
    if not {"path", "label"} <= set(df.columns):
        raise ValueError("index.csv must have 'path' and 'label' columns")

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )

    rows = []
    for i, row in df.iterrows():
        audio_path = row["path"]
        label = row["label"]
        filename = os.path.basename(str(audio_path))

        print(f"[{i+1}/{len(df)}] Processing {audio_path}")

        feat_df = smile.process_file(audio_path)  # one row
        feat_series = feat_df.iloc[0]
        feat_dict = feat_series.to_dict()
        feat_dict["filename"] = filename
        feat_dict["label"] = label
        rows.append(feat_dict)

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)
    print("✅ Saved OpenSMILE features to:", OUT_CSV)


if __name__ == "__main__":
    main()
