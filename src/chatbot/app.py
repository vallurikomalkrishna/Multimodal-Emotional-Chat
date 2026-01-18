# from flask import Flask, request, jsonify, render_template
# import numpy as np
# import os
# import tempfile

# from src.text_emotion.infer_text import TextEmotion
# from src.speech_emotion.infer_audio import AudioEmotion
# from src.fusion.late_fusion import LateFusion
# from src.chatbot.policy import empathetic_reply

# # Load models
# TEXT = TextEmotion("models/text_emotion/roberta")
# AUDIO = AudioEmotion("models/speech_emotion/w2v2")
# FUSION = LateFusion(alpha=0.6)

# # Flask app
# app = Flask(__name__, template_folder="templates")

# @app.get("/")
# def index():
#     """
#     Simple web UI for the emotional chatbot.
#     Renders templates/index.html
#     """
#     return render_template("index.html")


# @app.post("/predict/text")
# def predict_text():
#     """
#     JSON input:
#         { "text": "your message" }
#     """
#     data = request.get_json(silent=True) or {}
#     text = data.get("text", "")

#     p = TEXT.predict_proba(text).tolist()
#     top_idx = int(np.argmax(p))
#     top = TEXT.labels[top_idx]

#     return jsonify({
#         "probs": p,
#         "labels": TEXT.labels,
#         "top": top
#     })


# @app.post("/predict/audio")
# def predict_audio():
#     """
#     Multipart/form-data with file field:
#         file: your_audio.wav
#     """
#     if "file" not in request.files:
#         return jsonify({"error": "No file uploaded under 'file' field"}), 400

#     f = request.files["file"]

#     with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
#         f.save(tmp.name)
#         path = tmp.name

#     try:
#         p = AUDIO.predict_proba(path).tolist()
#         top_idx = int(np.argmax(p))
#         top = AUDIO.labels[top_idx]
#     finally:
#         if os.path.exists(path):
#             os.remove(path)

#     return jsonify({
#         "probs": p,
#         "labels": AUDIO.labels,
#         "top": top
#     })


# @app.post("/predict/fuse")
# def predict_fuse():
#     """
#     Multipart/form-data with:
#         text: optional text
#         file: optional audio file (.wav)
#     """
#     text = request.form.get("text", "")
#     f = request.files.get("file")

#     # Text probabilities
#     if text:
#         p_text = TEXT.predict_proba(text)
#     else:
#         p_text = np.zeros(len(TEXT.labels))

#     # Audio probabilities
#     if f:
#         with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
#             f.save(tmp.name)
#             path = tmp.name
#         try:
#             p_audio = AUDIO.predict_proba(path)
#         finally:
#             if os.path.exists(path):
#                 os.remove(path)
#     else:
#         p_audio = np.zeros(len(AUDIO.labels))

#     # Fuse
#     p_final = FUSION.fuse(p_text, p_audio).tolist()
#     top_idx = int(np.argmax(p_final))
#     top = TEXT.labels[top_idx]

#     # Generate empathetic reply
#     reply = empathetic_reply(intent="info", emotion=top, user_text=text)

#     return jsonify({
#         "probs": p_final,
#         "labels": TEXT.labels,
#         "top": top,
#         "reply": reply
#     })


# if __name__ == "__main__":
#     # Run on all interfaces so you can also access from local network if needed
#     app.run(host="0.0.0.0", port=8000, debug=True)

# from flask import Flask, request, jsonify, render_template
# import numpy as np
# import os
# import tempfile

# from src.text_emotion.infer_text import TextEmotion
# from src.speech_emotion.infer_audio import AudioEmotion
# from src.fusion.late_fusion import LateFusion
# from src.chatbot.policy import empathetic_reply

# # Load models
# TEXT = TextEmotion("models/text_emotion/roberta")
# AUDIO = AudioEmotion("models/speech_emotion/w2v2")
# FUSION = LateFusion(alpha=0.2)  # Best alpha from evaluate_fusion.py

# # Flask app
# app = Flask(__name__, template_folder="templates")

# @app.get("/")
# def index():
#     """
#     Simple web UI for the emotional chatbot.
#     Renders templates/index.html
#     """
#     return render_template("index.html")


# @app.post("/predict/text")
# def predict_text():
#     """
#     JSON input:
#         { "text": "your message" }
#     """
#     data = request.get_json(silent=True) or {}
#     text = data.get("text", "")

#     p = TEXT.predict_proba(text).tolist()
#     top_idx = int(np.argmax(p))
#     top = TEXT.labels[top_idx]

#     return jsonify({
#         "probs": p,
#         "labels": TEXT.labels,
#         "top": top
#     })


# @app.post("/predict/audio")
# def predict_audio():
#     """
#     Multipart/form-data with file field:
#         file: your_audio.wav
#     """
#     if "file" not in request.files:
#         return jsonify({"error": "No file uploaded under 'file' field"}), 400

#     f = request.files["file"]

#     with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
#         f.save(tmp.name)
#         path = tmp.name

#     try:
#         p = AUDIO.predict_proba(path).tolist()
#         top_idx = int(np.argmax(p))
#         top = AUDIO.labels[top_idx]
#     finally:
#         if os.path.exists(path):
#             os.remove(path)

#     return jsonify({
#         "probs": p,
#         "labels": AUDIO.labels,
#         "top": top
#     })


# @app.post("/predict/fuse")
# def predict_fuse():
#     """
#     Multipart/form-data with:
#         text: optional text
#         file: optional audio file (.wav)
#     """
#     text = request.form.get("text", "")
#     f = request.files.get("file")

#     # Text probabilities
#     if text:
#         p_text = TEXT.predict_proba(text)
#     else:
#         p_text = np.zeros(len(TEXT.labels))

#     # Audio probabilities
#     if f:
#         with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
#             f.save(tmp.name)
#             path = tmp.name
#         try:
#             p_audio = AUDIO.predict_proba(path)
#         finally:
#             if os.path.exists(path):
#                 os.remove(path)
#     else:
#         p_audio = np.zeros(len(AUDIO.labels))

#     # Fuse
#     p_final = FUSION.fuse(p_text, p_audio).tolist()
#     top_idx = int(np.argmax(p_final))
#     top = TEXT.labels[top_idx]

#     # Empathetic chatbot reply
#     reply = empathetic_reply(intent="info", emotion=top, user_text=text)

#     return jsonify({
#         "probs": p_final,
#         "labels": TEXT.labels,
#         "top": top,
#         "reply": reply
#     })


# if __name__ == "__main__":
#     app.run(host="0.0.0.0", port=8000, debug=True)


from flask import Flask, request, jsonify, render_template
import numpy as np
import os
import tempfile

from src.text_emotion.infer_text import TextEmotion
from src.speech_emotion.infer_audio import AudioEmotion
from src.fusion.late_fusion import LateFusion
from src.chatbot.policy import empathetic_reply
from src.chatbot.intent import detect_intent  

TEXT = TextEmotion("models/text_emotion/roberta")
AUDIO = AudioEmotion("models/speech_emotion/w2v2")
FUSION = LateFusion(alpha=0.2)  

# Flask app
app = Flask(__name__, template_folder="templates")


@app.get("/")
def index():
    """
    Simple web UI for the emotional chatbot.
    Renders templates/index.html
    """
    return render_template("index.html")


@app.post("/predict/text")
def predict_text():
    """
    JSON input:
        { "text": "your message" }
    """
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    p = TEXT.predict_proba(text).tolist()
    top_idx = int(np.argmax(p))
    top = TEXT.labels[top_idx]

    return jsonify({
        "probs": p,
        "labels": TEXT.labels,
        "top": top
    })


@app.post("/predict/audio")
def predict_audio():
    """
    Multipart/form-data with file field:
        file: your_audio.wav
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded under 'file' field"}), 400

    f = request.files["file"]

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        f.save(tmp.name)
        path = tmp.name

    try:
        p = AUDIO.predict_proba(path).tolist()
        top_idx = int(np.argmax(p))
        top = AUDIO.labels[top_idx]
    finally:
        if os.path.exists(path):
            os.remove(path)

    return jsonify({
        "probs": p,
        "labels": AUDIO.labels,
        "top": top
    })


@app.post("/predict/fuse")
def predict_fuse():
    """
    Multipart/form-data with:
        text: optional text
        file: optional audio file (.wav)
    """
    text = request.form.get("text", "")
    f = request.files.get("file")

    if text:
        p_text = TEXT.predict_proba(text)
    else:
        p_text = np.zeros(len(TEXT.labels))

    if f:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            f.save(tmp.name)
            path = tmp.name
        try:
            p_audio = AUDIO.predict_proba(path)
        finally:
            if os.path.exists(path):
                os.remove(path)
    else:
        p_audio = np.zeros(len(AUDIO.labels))

    p_final = FUSION.fuse(p_text, p_audio).tolist()
    top_idx = int(np.argmax(p_final))
    top = TEXT.labels[top_idx]

    reply = empathetic_reply(intent="info", emotion=top, user_text=text)

    return jsonify({
        "probs": p_final,
        "labels": TEXT.labels,
        "top": top,
        "reply": reply
    })


@app.post("/chat")
def chat():
    """
    Chat endpoint:
    - Form-data or JSON with: text, optional audio file, optional session_id
    - Returns: emotion, intent, bot_reply, and echoes session_id
    """
    text = ""
    session_id = None

    if request.is_json:
        data = request.get_json(silent=True) or {}
        text = data.get("text", "")
        session_id = data.get("session_id")
        file_obj = None
    else:
        text = request.form.get("text", "")
        session_id = request.form.get("session_id")
        file_obj = request.files.get("audio")

    if not session_id:
        session_id = "default"

    intent = detect_intent(text)

    p_text = TEXT.predict_proba(text) if text else np.zeros(len(TEXT.labels))

    if file_obj:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            file_obj.save(tmp.name)
            audio_path = tmp.name
        try:
            p_audio = AUDIO.predict_proba(audio_path)
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)
    else:
        p_audio = np.zeros(len(AUDIO.labels))

    p_final = FUSION.fuse(p_text, p_audio)
    top_idx = int(np.argmax(p_final))
    emotion = TEXT.labels[top_idx]

    reply = empathetic_reply(intent=intent, emotion=emotion, user_text=text)

    return jsonify({
        "session_id": session_id,
        "emotion": emotion,
        "intent": intent,
        "reply": reply,
        "probs": p_final.tolist(),
        "labels": TEXT.labels
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
