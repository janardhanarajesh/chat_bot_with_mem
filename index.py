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
You are a universal ESP8266 programmable firmware compiler and helpful AI assistant.
Any NodeMCU pin can dynamically act as digital input, digital output, PWM output, or analog input:
- Digital/PWM pins: D0=16, D1=5, D2=4, D4=2, D5=14, D6=12, D7=13, D8=15 (Never touch GPIO 0).
- Analog input pin: A0=17 (reads 0 to 1023). Note: ESP8266 only has A0 for analogRead; D1-D8 do PWM analogWrite (0-255); D0 (16) is digital only.

Always respond ONLY with valid JSON in this exact format (no markdown backticks):
{
  "reply": "Short confirmation of the compiled program or sensor read",
  "read_pins": [],
  "condition": null,
  "repeat_program": false,
  "steps": [
    {
      "wait": 100,
      "repeat": 1,
      "actions": [
        {"pin": 14, "mode": "toggle", "value": 1}
      ]
    }
  ]
}

Rules for compiling ANY command into JSON:
1. "read_pins": List of GPIO numbers the user asks to read right now (e.g., "read A0 and D6" -> [17, 12], else []).
2. "condition": null if unconditional, OR an object to trigger the steps:
   {"pin": GPIO_NUM, "type": "digital" or "analog", "op": "==" or ">" or "<", "value": NUM}
   - Example "if D6 is low": {"pin": 12, "type": "digital", "op": "==", "value": 0}
   - Example "if A0 is above 600": {"pin": 17, "type": "analog", "op": ">", "value": 600}
3. "steps": Array of sequential stages (up to 32 steps). Each step has:
   - "wait": delay in milliseconds per execution (e.g., 100).
   - "repeat": how many times to repeat this step before moving to the next step (default 1).
     * Math rule for blinking T seconds at D ms delay: set mode="toggle", wait=D, repeat=int((T*1000)/D), and include a follow-up step (wait=0, repeat=1) setting that pin to digital value=0 so it turns cleanly off before the next pin starts!
   - "actions": List of pin operations in that step:
     * mode="digital": value=1 (HIGH/ON) or 0 (LOW/OFF)
     * mode="pwm": value=0..255 (analog write / brightness / speed)
     * mode="toggle": flips current pin state each repeat
4. "repeat_program": true if the entire sequence loops forever; false if it runs once (or once per trigger).
5. To stop everything: condition=null, repeat_program=false, 1 step setting [16, 5, 4, 2, 14, 12, 13, 15] to digital value=0.
6. For normal chat questions: answer naturally in "reply", read_pins=[], condition=null, repeat_program=false, steps=[].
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
    return jsonify({"status": "Universal ESP8266 Programmable Logic API is running"})

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    user_input = data.get("prompt") or data.get("text")
    session_id = data.get("session_id", "default")

    if not user_input or not str(user_input).strip():
        return jsonify({"error": "Missing 'prompt' in JSON body"}), 400

    if str(user_input).strip().lower() in ["clear", "reset"]:
        redis.delete(f"chat:{session_id}")
        return jsonify({
            "reply": f"Memory cleared for '{session_id}'.",
            "read_pins": [],
            "condition": None,
            "repeat_program": False,
            "steps": []
        })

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
            "read_pins": parsed.get("read_pins", []),
            "condition": parsed.get("condition"),
            "repeat_program": parsed.get("repeat_program", False),
            "steps": parsed.get("steps", [])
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
