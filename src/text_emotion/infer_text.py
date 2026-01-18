import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# class TextEmotion:
#     def __init__(self, path="models/text_emotion/roberta"):
#         self.labels = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]
#         self.tok = AutoTokenizer.from_pretrained(path)
#         self.model = AutoModelForSequenceClassification.from_pretrained(path)
#         self.model.eval()

class TextEmotion:
    def __init__(self, path="models/text_emotion/ravdess_roberta"):
        self.labels = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.eval()


    def predict_proba(self, text:str)->np.ndarray:
        with torch.no_grad():
            x = self.tok(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
            logits = self.model(**x).logits[0].cpu().numpy()
            e = np.exp(logits - logits.max())
            return e / e.sum()
