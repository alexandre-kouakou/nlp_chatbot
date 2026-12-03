"""
The chatbot "brain": predict the intent of a message and pick a reply.
"""
import json
import pickle
import random
from preprocess import clean_text

INTENTS_FILE = "data/intents.json"
MODEL_FILE = "model/chatbot_model.pkl"

CONFIDENCE_THRESHOLD = 0.45

FALLBACK_REPLY = ("Sorry, I didn't understand that. You can ask me about admissions, "
                  "fees, courses, timings, hostel, library, scholarships or placements.")

with open(MODEL_FILE, "rb") as f:
    model = pickle.load(f)

with open(INTENTS_FILE, encoding="utf-8") as f:
    responses = {intent["tag"]: intent["responses"] for intent in json.load(f)["intents"]}

def get_response(message):
    """Return (reply, intent, confidence) for a user message."""
    cleaned = clean_text(message)
    if not cleaned:
        return FALLBACK_REPLY, None, 0.0

    probabilities = model.predict_proba([cleaned])[0]
    best_index = probabilities.argmax()
    intent = model.classes_[best_index]
    confidence = float(probabilities[best_index])

    if confidence < CONFIDENCE_THRESHOLD:
        return FALLBACK_REPLY, None, confidence

    reply = random.choice(responses[intent])
    return reply, intent, confidence

if __name__ == "__main__":
    print("SunBot (terminal mode). Type 'quit' to stop.")
    while True:
        text = input("You: ")
        if text.lower() == "quit":
            break
        reply, intent, confidence = get_response(text)
        print(f"Bot: {reply}   [intent = {intent}, confidence = {confidence:.2f}]")