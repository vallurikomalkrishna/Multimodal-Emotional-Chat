import os
import sys
import csv
import whisper

# =========================
# FORCE FFMPEG PATH (Windows Winget install)
# =========================
ffmpeg_dir = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links")
if os.path.isdir(ffmpeg_dir):
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
else:
    print("WARNING: ffmpeg folder not found:", ffmpeg_dir, file=sys.stderr)

# =========================
# DATASET SETTINGS
# =========================
DATASET_PATH = r"C:\Users\vallu\Downloads\dissertaion\komal\emotional chatbot\chatbot4\data\ravdess"
OUTPUT_FILE = "ravdess_text_dataset.csv"

# Load Whisper
model = whisper.load_model("base")

emotion_labels = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

rows = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.endswith(".wav"):
            file_path = os.path.join(root, file)

            parts = file.split('-')
            emotion_code = parts[2]
            emotion = emotion_labels.get(emotion_code, "unknown")

            print(f"Processing {file}  --> {emotion}")

            result = model.transcribe(file_path)
            transcript = result["text"].strip()

            rows.append([file, emotion, transcript])

# Save to CSV
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "emotion", "transcript"])
    writer.writerows(rows)

print("DONE! Saved as", OUTPUT_FILE)
