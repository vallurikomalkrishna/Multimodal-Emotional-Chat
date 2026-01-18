from src.text_emotion.infer_text import TextEmotion

clf = TextEmotion("models/text_emotion/ravdess_roberta")

samples = [
    "Kids are talking by the door.",
    "Dogs are sitting by the door.",
    "I am so happy today!",
    "This really makes me angry.",
    "I feel a bit nervous about the exam.",
    "Thanks, that was very helpful."
]

for t in samples:
    probs = clf.predict_proba(t)
    top = clf.labels[probs.argmax()]
    print(f"{t}  ->  {top}")
