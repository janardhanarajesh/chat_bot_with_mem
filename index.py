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

PIN_MAP = {
    "D0": 16, "16": 16,
    "D1": 5,  "5": 5,
    "D2": 4,  "4": 4,
    "D4": 2,  "2": 2,
    "A0": 17, "17": 17,
}

def normalize_pin(val):
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        return PIN_MAP.get(val.strip().upper(), -1)
    return -1

SYSTEM_PROMPT = """
You are a universal ESP8266 programmable firmware compiler and helpful AI assistant.
Pin mapping on NodeMCU ESP8266:
- Available free pins while INMP441 I2S mic is active: D0=16, D1=5, D2=4, D4=2, and analog A0=17.
- NEVER use D5(14), D6(12), D7(13), or D8(15) because ESP8266 I2S hardware locks those pins. Never touch GPIO 0. D0(16) supports digital HIGH/LOW only (no PWM or Servo).

Always respond ONLY with valid JSON in this exact format (no markdown backticks):
{
  "transcript": "Exact words spoken by the user (empty string if text input)",
  "reply": "Short confirmation of the compiled program, sensor read, or answer",
  "reads": [],
  "condition": null,
  "repeat_program": false,
  "steps": [
    {
      "wait": 100,
      "repeat": 1,
      "actions": [
        {"pin": 5, "mode": "digital", "value": 1}
      ]
    }
  ]
}

Rules for compiling ANY command into JSON:
1. CRITICAL: Every "pin", "trig", and "echo" value MUST be a JSON integer GPIO number (16, 5, 4, 2, or 17), NEVER a string like "D1" or "5".
2. "reads": List of immediate sensor/pin reads requested right now:
   - Digital pin: {"type": "digital", "pin": GPIO_NUM}
   - Analog A0: {"type": "analog", "pin": 17}
   - DHT11 temp/humidity: {"type": "dht11", "pin": DATA_GPIO}
   - Ultrasonic distance (cm): {"type": "ultrasonic", "trig": TRIG_GPIO, "echo": ECHO_GPIO}
3. "condition": null if unconditional, OR a dynamic trigger object:
   - Digital: {"type": "digital", "pin": GPIO_NUM, "op": "==", "value": 0 or 1}
   - Analog A0: {"type": "analog", "pin": 17, "op": ">" or "<", "value": 0..1023}
   - DHT11 temp (°C): {"type": "dht_temp", "pin": DATA_GPIO, "op": ">" or "<", "value": NUM}
   - DHT11 humidity (%): {"type": "dht_hum", "pin": DATA_GPIO, "op": ">" or "<", "value": NUM}
   - Ultrasonic (cm): {"type": "ultrasonic", "trig": TRIG_GPIO, "echo": ECHO_GPIO, "op": "<" or ">", "value": NUM}
4. "steps": Array of sequential stages (up to 32 steps):
   - "wait": delay in milliseconds per repeat (e.g., 100).
   - "repeat": how many times to repeat this step before moving to the next step (default 1).
     * Blink math rule: To blink a pin for T seconds at D ms delay, set mode="toggle", wait=D, repeat=int((T*1000)/D), and add a follow-up step (wait=0, repeat=1) setting that pin to digital value=0 before starting the next pin.
   - "actions":
     * mode="digital": value=1 (ON/HIGH) or 0 (OFF/LOW)
     * mode="pwm": value=0..255 (brightness/speed)
     * mode="toggle": flips pin state each repeat
     * mode="servo": value=0..180 (servo angle in degrees)
5. "repeat_program": true if the whole sequence loops forever; false if it runs once (or once per condition trigger).
6. To stop/turn off everything: reads=[], condition=null, repeat_program=false, 1 step setting [16, 5, 4, 2] to digital value=0.
7. For normal chat questions: answer naturally in "reply", reads=[], condition=null, repeat_program=false, steps=[].
8. For audio input: transcribe the spoken words accurately into "transcript" (fixing phonetic pin names like "D one" -> "D1", "A zero" -> "A0"), then compile the command normally. If the audio is silent or unintelligible, set "transcript": "", "reply": "Didn't catch that.", and leave all actions empty.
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

def save_history(chat, session_id="default", voice_transcript=""):
    serialized = []
    history = chat.get_history()
    for i, msg in enumerate(history):
        text_parts = [part.text for part in msg.parts if part.text]
        # Store the actual spoken words instead of the generic transcription prompt
        if i == len(history) - 2 and msg.role == "user" and voice_transcript:
            text_parts = [voice_transcript]
        if text_parts:
            serialized.append({"role": msg.role, "parts": text_parts})
    redis.set(f"chat:{session_id}", json.dumps(serialized[-20:]))

def run_ai_pipeline(message_content, session_id="default", is_voice=False):
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json"
        ),
        history=load_history(session_id),
    )
    response = chat.send_message(message_content)

    raw_text = response.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    parsed = json.loads(raw_text)
    transcript = parsed.get("transcript", "").strip()

    # Only save to Redis if text input OR valid non-empty voice transcript
    if not is_voice or transcript:
        save_history(chat, session_id, voice_transcript=transcript if is_voice else "")

    reads = parsed.get("reads") or []
    for r in reads:
        if "pin" in r:
            r["pin"] = normalize_pin(r["pin"])
        if "trig" in r:
            r["trig"] = normalize_pin(r["trig"])
        if "echo" in r:
            r["echo"] = normalize_pin(r["echo"])

    cond = parsed.get("condition")
    if isinstance(cond, dict):
        if "pin" in cond:
            cond["pin"] = normalize_pin(cond["pin"])
        if "trig" in cond:
            cond["trig"] = normalize_pin(cond["trig"])
        if "echo" in cond:
            cond["echo"] = normalize_pin(cond["echo"])

    steps = parsed.get("steps") or []
    for step in steps:
        for act in step.get("actions") or []:
            act["pin"] = normalize_pin(act.get("pin"))

    return {
        "transcript": transcript,
        "reply": parsed.get("reply", ""),
        "reads": reads,
        "condition": cond,
        "repeat_program": parsed.get("repeat_program", False),
        "steps": steps
    }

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
            "transcript": "",
            "reply": f"Memory cleared for '{session_id}'.",
            "reads": [],
            "condition": None,
            "repeat_program": False,
            "steps": []
        })

    try:
        return jsonify(run_ai_pipeline(user_input, session_id, is_voice=False))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/voice", methods=["POST"])
def voice():
    audio_bytes = request.get_data()
    session_id = request.args.get("session_id", "esp8266")

    if not audio_bytes:
        return jsonify({"error": "No WAV audio bytes received"}), 400

    try:
        audio_part = types.Part.from_bytes(
            data=audio_bytes,
            mime_type="audio/wav",
        )
        prompt_part = types.Part.from_text(
            text="Transcribe this voice command and compile the ESP8266 JSON action."
        )
        result = run_ai_pipeline([audio_part, prompt_part], session_id, is_voice=True)

        if result["transcript"].strip().lower().rstrip(".") in ["clear", "reset", "clear memory"]:
            redis.delete(f"chat:{session_id}")
            result["reply"] = f"Memory cleared for '{session_id}'."

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/history", methods=["GET"])
def get_history():
    session_id = request.args.get("session_id", "esp8266")
    try:
        raw = redis.get(f"chat:{session_id}")
        items = json.loads(raw) if isinstance(raw, str) else (raw or [])
        return jsonify({
            "redis_connected": True,
            "session_id": session_id,
            "saved_messages": len(items),
            "history": items
        })
    except Exception as e:
        return jsonify({"redis_connected": False, "error": str(e)}), 500

@app.route("/reset", methods=["POST"])
def reset():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id", "default")
    redis.delete(f"chat:{session_id}")
    return jsonify({"status": f"Memory cleared for '{session_id}'"})

if __name__ == "__main__":
    app.run(debug=True)
