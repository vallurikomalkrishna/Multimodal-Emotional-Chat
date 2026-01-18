import sys

from src.text_emotion.speech_to_text_emotion import SpeechToTextEmotion


def main():
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python -m src.text_emotion.demo_speech_to_text_emotion path/to/audio.wav path/to/text_model_dir [whisper_model]")
        print("\nExample:")
        print("  python -m src.text_emotion.demo_speech_to_text_emotion "
              "data/ravdess/Actor_01/03-01-01-01-01-01-01.wav "
              "models/text_emotion/ravdess_roberta base")
        sys.exit(1)

    audio_path = sys.argv[1]
    text_model_dir = sys.argv[2]
    asr_model = sys.argv[3] if len(sys.argv) > 3 else "base"

    pipe = SpeechToTextEmotion(
        asr_model_name=asr_model,
        text_model_dir=text_model_dir,
    )

    result = pipe.predict_proba(audio_path)

    print("\n=== Speech-to-Text + Text Emotion ===")
    print("Audio path:", audio_path)
    print("Transcript:", result["transcript"])
    print("Top text emotion:", result["top_label"])
    print("Confidence:", f"{result['top_confidence']:.3f}")
    print("All probabilities (label: prob):")
    for label, p in zip(result["labels"], result["probs"]):
        print(f"  {label:9s}: {p:.3f}")


if __name__ == "__main__":
    main()
