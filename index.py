import json
import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS
from google import genai
from google.genai import types
from upstash_redis import Redis

load_dotenv()

app = Flask(__name__)
CORS(app)

client = genai.Client()
redis = Redis(
    url=os.environ.get("KV_REST_API_URL"),
    token=os.environ.get("KV_REST_API_TOKEN"),
) # Automatically reads KV_REST_API_URL & KV_REST_API_TOKEN

def load_history(session_id="default"):
    raw = redis.get(f"chat:{session_id}")
    if not raw:
        return []
    raw_data = json.loads(raw) if isinstance(raw, str) else raw
    return [
        types.Content(
            role=item["role"],
            parts=[types.Part.from_text(text=text) for text in item["parts"]]
        )
        for item in raw_data
    ]

def save_history(chat, session_id="default"):
    serialized = [
        {
            "role": msg.role,
            "parts": [part.text for part in msg.parts if part.text]
        }
        for msg in chat.get_history()
    ]
    # Keep only the last 20 messages to stay within free-tier token limits
    redis.set(f"chat:{session_id}", json.dumps(serialized[-20:]))

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "API with permanent Redis memory is running"})

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    user_input = data.get("prompt") or data.get("text")
    session_id = data.get("session_id", "default")

    if not user_input or not str(user_input).strip():
        return jsonify({"error": "Missing 'prompt' in JSON body"}), 400

    try:
        chat = client.chats.create(
            model="gemini-3.5-flash-lite",
            history=load_history(session_id),
        )
        response = chat.send_message(user_input)
        save_history(chat, session_id)

        return jsonify({"reply": response.text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
