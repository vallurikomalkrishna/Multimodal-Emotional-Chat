import json, pandas as pd, argparse

def main(args):
    df = pd.read_csv(args.input_path)
    with open(args.map_path) as f:
        mapping = json.load(f)

    inv = {}
    for target, sources in mapping.items():
        for s in sources:
            inv[s] = target

    def map_row(row):
        labs = []
        if "labels" in df.columns and isinstance(row.get("labels"), str):
            labs = [l.strip() for l in row["labels"].split(",") if l.strip()]
        else:
            for src in inv.keys():
                if src in df.columns and row.get(src, 0) == 1:
                    labs.append(src)
        for target, sources in mapping.items():
            if any(l in sources for l in labs):
                return target
        return None

    df["mapped_label"] = df.apply(map_row, axis=1)
    out = df.dropna(subset=["mapped_label"])[["text", "mapped_label"]]
    out.to_csv(args.output_path, index=False)
    print(f"Saved {len(out)} mapped rows to {args.output_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input_path", required=True)
    p.add_argument("--map_path", required=True)
    p.add_argument("--output_path", required=True)
    main(p.parse_args())
