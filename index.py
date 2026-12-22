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
)

SYSTEM_PROMPT = """
You are an ESP8266 hardware controller and helpful AI assistant.
Map NodeMCU pin labels to GPIO numbers:
D0=16, D1=5, D2=4, D4=2, D5=14, D6=12, D7=13, D8=15.
(Never touch GPIO 0 because it is the FLASH button).

Always respond ONLY with valid JSON in this exact format (no markdown backticks):
{
  "reply": "Short helpful response",
  "actions": [
    {"pin": 5, "mode": "digital", "value": 1}
  ]
}

Rules:
- For ON/HIGH: mode="digital", value=1
- For OFF/LOW: mode="digital", value=0
- For PWM/brightness/speed (0-100% mapped to 0-255): mode="pwm", value=0..255
- Note: GPIO 16 (D0) only supports digital (0 or 1), not PWM.
- If the user says "all pins", apply the action to pins [16, 5, 4, 2, 14, 12, 13, 15].
- If it is a normal chat question with no hardware command, answer naturally in "reply" and set "actions": [].
"""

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
    serialized = []
    for msg in chat.get_history():
        text_parts = [part.text for part in msg.parts if part.text]
        if text_parts:
            serialized.append({"role": msg.role, "parts": text_parts})
    redis.set(f"chat:{session_id}", json.dumps(serialized[-20:]))

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "ESP8266 Text & GPIO API is running"})

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    user_input = data.get("prompt") or data.get("text")
    session_id = data.get("session_id", "default")

    if not user_input or not str(user_input).strip():
        return jsonify({"error": "Missing 'prompt' in JSON body"}), 400

    # Built-in text command to wipe Redis history
    if str(user_input).strip().lower() in ["clear", "reset"]:
        redis.delete(f"chat:{session_id}")
        return jsonify({"reply": f"Memory cleared for '{session_id}'.", "actions": []})

    try:
        chat = client.chats.create(
            model="gemini-3.5-flash-lite",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json"
            ),
            history=load_history(session_id),
        )
        response = chat.send_message(user_input)
        save_history(chat, session_id)

        parsed = json.loads(response.text)
        return jsonify({
            "reply": parsed.get("reply", ""),
            "actions": parsed.get("actions", [])
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/reset", methods=["POST"])
def reset():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id", "default")
    redis.delete(f"chat:{session_id}")
    return jsonify({"status": f"Memory cleared for '{session_id}'"})

if __name__ == "__main__":
    app.run(debug=True)
