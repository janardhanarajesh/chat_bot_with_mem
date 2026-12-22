import json
import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)
CORS(app)

client = genai.Client()

# Use /tmp on Vercel (since the root folder is read-only in serverless environments)
HISTORY_FILE = "/tmp/chat_history.json" if os.environ.get("VERCEL") else "chat_history.json"


def load_history():
    """Reads JSON from disk and converts it into SDK Content objects."""
    if not os.path.exists(HISTORY_FILE):
        return []

    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    history = []
    for item in raw_data:
        parts = [types.Part.from_text(text=text) for text in item["parts"]]
        history.append(types.Content(role=item["role"], parts=parts))
    return history


def save_history(chat):
    """Extracts roles and text from the chat session and writes to JSON."""
    serialized = []
    for message in chat.get_history():
        text_parts = [part.text for part in message.parts if part.text]
        serialized.append({"role": message.role, "parts": text_parts})

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(serialized, f, indent=2)


@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "API is running. Send POST requests to /ask"})


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    user_input = data.get("prompt") or data.get("text")

    if not user_input or not str(user_input).strip():
        return jsonify({"error": "Missing 'prompt' in JSON body"}), 400

    try:
        # Load previous history and create a chat session for this request
        chat = client.chats.create(
            model="gemini-3.5-flash-lite",
            history=load_history(),
        )

        response = chat.send_message(user_input)
        save_history(chat)

        return jsonify({"reply": response.text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)