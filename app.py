"""
Routes: GET - POST/chat - GET/health

Run locally:  python app.py   then open http://127.0.0.1:5000
"""
import os
from flask import Flask, jsonify, render_template, request
from chatbot import get_response

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "Please send a message."}), 400

    reply, intent, confidence = get_response(message)
    return jsonify({
        "reply": reply,
        "intent": intent,
        "confidence": round(confidence, 2),
    })

@app.route("/health")
def health():
    return "ok"

if __name__ == "__main__":
    # Render gives the port in the PORT environment variable; locally we use 5000
    port = int(os.environ.get("PORT", 5000))
    app.run(host = "0.0.0.0", port = port, debug = True)