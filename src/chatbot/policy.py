def empathetic_reply(intent: str, emotion: str, user_text: str) -> str:
    emotion = (emotion or "neutral").lower()
    intent = (intent or "info").lower()

    if emotion in ("sad", "fearful"):
        base = "I’m really sorry you’re feeling this way. I’m here to support you. "
    elif emotion in ("angry", "disgust"):
        base = "I can see this is frustrating. Let’s sort it out together. "
    elif emotion in ("happy", "surprised"):
        base = "That’s great to hear! I’m glad things are going well. "
    elif emotion == "calm":
        base = "You sound quite calm and collected. "
    else:
        base = "Thanks for sharing that. "

    if intent == "emotional_support":
        follow = "Would you like to talk a bit more about how you’re feeling?"
    elif intent == "task":
        follow = "Tell me what you’d like to get done and I’ll walk you through it step by step."
    elif intent == "info":
        follow = "What would you like to know or understand better?"
    else:  
        follow = "How can I help you right now?"

    return base + follow
