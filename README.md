# EmoChat — Multimodal Empathetic Chatbot (Starter)

This repository scaffolds your MSc project: *Designing Emotionally Intelligent Chatbots with Multimodal Emotion Detection and Empathetic Responses*.

## Quick Start
```bash
python -m venv .venv
 .\.venv311\Scripts\Activate.ps1
pip install -r requirements.txt

# Download datasets (Kaggle CLI must be configured)
kaggle datasets download -d debarshichanda/goemotions -p data/goemotions --unzip
kaggle datasets download -d uwrfkaggler/ravdess-emotional-speech-audio -p data/ravdess --unzip

# Map GoEmotions labels
python src/utils/label_mapper.py --input_path data/goemotions/goemotions.csv --map_path configs/label_map.json --output_path data/goemotions/goemotions_mapped.csv

# Train
python src/text_emotion/train_text.py
python src/speech_emotion/train_ser_w2v2.py

# Run API
export PYTHONPATH=.
python src/chatbot/app.py
```

## Structure
- `src/text_emotion`: Text model training & inference (RoBERTa)
- `src/speech_emotion`: SER training & inference (Wav2Vec2)
- `src/fusion`: Late-fusion utilities
- `src/chatbot`: Flask API, empathy policy, UI hookup
- `src/utils`: helpers (label mapping, ASR, etc.)


evaluate speech emotion - python -m src.speech_emotion.evaluate_audio 

Evaluate text emotion - python -m src.text_emotion.evaluate_text