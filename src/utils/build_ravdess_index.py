import os, csv, argparse

EMO_MAP = {
    '01':'neutral','02':'calm','03':'happy','04':'sad','05':'angry','06':'fearful','07':'disgust','08':'surprised'
}

def main(root, out_csv):
    rows = [("path","label")]
    for dp, dn, fnames in os.walk(root):
        for fn in fnames:
            if not fn.lower().endswith(('.wav','.flac','.mp3','.m4a')):
                continue
            parts = fn.split('-')
            if len(parts) >= 3:
                emo_code = parts[2]
                label = EMO_MAP.get(emo_code)
                if label:
                    rows.append((os.path.join(dp, fn), label))
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(rows)
    print(f"Wrote {len(rows)-1} entries to {out_csv}")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/ravdess')
    ap.add_argument('--out', default='data/ravdess/index.csv')
    a = ap.parse_args()
    main(a.root, a.out)
