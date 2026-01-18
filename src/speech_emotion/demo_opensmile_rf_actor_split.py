import sys
import numpy as np
from src.speech_emotion.infer_opensmile_rf_actor_split import OpenSmileRFACTOR

LABELS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.speech_emotion.demo_opensmile_rf_actor_split <wav_path>")
        sys.exit(1)

    wav_path = sys.argv[1]
    bundle_path = "models/speech_emotion/opensmile_rf_actor_split/opensmile_rf_actor_split.joblib"

    model = OpenSmileRFACTOR(bundle_path)
    p = model.predict_proba(wav_path)
    pred = LABELS[int(np.argmax(p))]

    print("\n=== OpenSMILE + RF (Actor-split) Inference ===")
    print("Wav:", wav_path)
    print("Pred:", pred)
    print("Probs:", [round(float(x), 3) for x in p.tolist()])

if __name__ == "__main__":
    main()
