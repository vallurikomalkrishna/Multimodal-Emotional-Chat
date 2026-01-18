from src.text_emotion.infer_text import TextEmotion
clf = TextEmotion("models/text_emotion/roberta")
for t in [
    "I am so happy today!",
    "This really makes me angry.",
    "I feel a bit nervous about the exam.",
    "Thanks, that was very helpful.",
]:
    p = clf.predict_proba(t)
    top = clf.labels[p.argmax()]
    print(f"{t}  ->  {top}")
