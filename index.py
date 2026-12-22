import json
import os
from dotenv import load_dotenvimport json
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
You are an ESP8266 voice hardware controller. Map NodeMCU labels to GPIO numbers:
D0=16, D1=5, D2=4, D7=13, D8=15. (Never touch GPIO 0, 2, 12, 14 because they are used by the microphone and button).
Always respond ONLY with valid JSON in this exact format (no markdown backticks):
{
  "reply": "Short confirmation message",
  "actions": [
    {"pin": 5, "mode": "digital", "value": 1}
  ]
}
Rules:
- For ON/HIGH: mode="digital", value=1
- For OFF/LOW: mode="digital", value=0
- For PWM/brightness/speed (0-100% mapped to 0-255): mode="pwm", value=0..255
- If the user says "all pins", apply the action to pins [16, 5, 4, 13, 15].
- If it is a normal chat question with no hardware command, return "actions": [].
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
    return jsonify({"status": "ESP8266 Voice & GPIO API is running"})

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    user_input = data.get("prompt") or data.get("text")
    session_id = data.get("session_id", "default")

    if not user_input or not str(user_input).strip():
        return jsonify({"error": "Missing 'prompt'"}), 400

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

@app.route("/voice", methods=["POST"])
def voice():
    audio_bytes = request.get_data()
    session_id = request.args.get("session_id", "esp8266")

    if not audio_bytes:
        return jsonify({"error": "No audio data received"}), 400

    try:
        audio_part = types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
        stt_response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                "Transcribe the exact words spoken in this audio. Output only the spoken text.",
                audio_part
            ]
        )
        transcript = (stt_response.text or "").strip()

        if not transcript:
            return jsonify({"transcript": "", "reply": "Could not hear clearly.", "actions": []})

        chat = client.chats.create(
            model="gemini-3.5-flash-lite",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json"
            ),
            history=load_history(session_id),
        )
        reply_response = chat.send_message(transcript)
        save_history(chat, session_id)

        parsed = json.loads(reply_response.text)
        return jsonify({
            "transcript": transcript,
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
