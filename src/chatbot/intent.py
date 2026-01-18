import re

def detect_intent(user_text: str) -> str:
    """
    Very simple rule-based intent detection.
    Returns one of: 'info', 'task', 'emotional_support', 'smalltalk'
    """
    if not user_text:
        return "smalltalk"

    text = user_text.lower()

    if any(w in text for w in ["what", "why", "how", "when", "where", "help me with", "can you explain"]):
        return "info"

    if any(w in text for w in ["book", "schedule", "set reminder", "register", "sign up", "create", "update"]):
        return "task"

    if any(w in text for w in ["stressed", "sad", "depressed", "anxious", "worried", "angry", "upset", "lonely", "tired", "overwhelmed"]):
        return "emotional_support"

    if any(w in text for w in ["hi", "hello", "hey", "how are you", "what's up"]):
        return "smalltalk"

    return "info"
