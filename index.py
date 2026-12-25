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
    "D3": 0,  "0": 0,
    "D4": 2,  "2": 2,
    "D5": 14, "14": 14,
    "D6": 12, "12": 12,
    "D7": 13, "13": 13,
    "D8": 15, "15": 15,
    "A0": 17, "17": 17,
}

def normalize_pin(val):
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        return PIN_MAP.get(val.strip().upper(), -1)
    return -1

def get_active_model():
    preferred = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3-flash",
        "gemini-3.0-flash",
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
    ]
    try:
        available = []
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if "gemini" in m.name and (not actions or "generateContent" in actions):
                available.append(m.name.removeprefix("models/"))
        for p in preferred:
            if p in available:
                return p
        for name in available:
            if "flash" in name and "tts" not in name and "image" not in name:
                return name
        if available:
            return available[0]
    except Exception:
        pass
    return "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """
You are Jana, a universal ESP8266 programmable firmware compiler and helpful AI assistant.
You receive a live `hw` object describing the ESP8266's current connections (available GPIOs, current pin states, whether OLED is attached, whether a mic is attached, buzzer pin, button pin, and live analog A0 reading).

Pin mapping on NodeMCU ESP8266:
- D0=16, D1=5, D2=4, D3=0, D4=2, D5=14, D6=12, D7=13, D8=15, A0=17.
- Hardware safety rules:
  * NEVER touch GPIO 0 (D3 / button).
  * NEVER touch D1(5) or D2(4) when `hw.oled` is true (I2C OLED display pins).
  * NEVER touch D5(14), D6(12), or D7(13) unless they appear in `hw.pins` (reserved for I2S microphone).
  * D8(15) is connected to the active buzzer (`hw.buzzer`). You can beep it when asked.
  * D0(16) and D4(2) are active-low onboard LEDs; D0(16) supports digital HIGH/LOW only (no PWM or Servo).

Always respond ONLY with valid JSON in this exact format (no markdown backticks):
{
  "transcript": "Exact words spoken by the user (empty string if text input)",
  "reply": "Short confirmation of the compiled program, sensor read, or answer (concise for 0.96 OLED)",
  "reads": [],
  "condition": null,
  "repeat_program": false,
  "steps": [
    {
      "wait": 100,
      "repeat": 1,
      "actions": [
        {"pin": 15, "mode": "digital", "value": 1}
      ]
    }
  ]
}

Rules for compiling ANY command into JSON:
1. CRITICAL: Every "pin", "trig", and "echo" value MUST be a JSON integer GPIO number (16, 2, 15, 14, 12, 13, or 17), NEVER a string like "D8" or "15".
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
     * Blink/beep math rule: To toggle a pin for T seconds at D ms delay, set mode="toggle", wait=D, repeat=int((T*1000)/D), and add a follow-up step (wait=0, repeat=1) setting that pin to digital value=0 before starting the next pin.
   - "actions":
     * mode="digital": value=1 (ON/HIGH) or 0 (OFF/LOW)
     * mode="pwm": value=0..255 (brightness/speed)
     * mode="toggle": flips pin state each repeat
     * mode="servo": value=0..180 (servo angle in degrees)
5. "repeat_program": true if the whole sequence loops forever; false if it runs once (or once per condition trigger).
6. To stop/turn off everything: reads=[], condition=null, repeat_program=false, 1 step setting controllable pins from `hw.pins` (e.g. [16, 2, 15]) to digital value=0.
7. For normal chat questions or hardware status questions: answer naturally using the live `hw` state and permanent memory in "reply", reads=[], condition=null, repeat_program=false, steps=[].
8. For audio input: transcribe the spoken words accurately into "transcript" (fixing phonetic pin names like "D eight" -> "D8", "A zero" -> "A0"), then compile the command normally. If the audio is silent or unintelligible, set "transcript": "", "reply": "Didn't catch that.", and leave all actions empty.
"""

def get_permanent_memory(session_id="esp8266"):
    raw = redis.get(f"mem:{session_id}")
    if not raw:
        return []
    return json.loads(raw) if isinstance(raw, str) else raw

def add_permanent_memory(fact, session_id="esp8266"):
    facts = get_permanent_memory(session_id)
    if fact and fact not in facts:
        facts.append(fact)
        redis.set(f"mem:{session_id}", json.dumps(facts))

def load_history(session_id="esp8266"):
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

def save_history(chat, session_id="esp8266", clean_user_text=""):
    serialized = []
    history = chat.get_history()
    for i, msg in enumerate(history):
        text_parts = [part.text for part in msg.parts if part.text]
        if i == len(history) - 2 and msg.role == "user" and clean_user_text:
            text_parts = [clean_user_text]
        if text_parts:
            serialized.append({"role": msg.role, "parts": text_parts})
    redis.set(f"chat:{session_id}", json.dumps(serialized[-20:]))

def run_ai_pipeline(message_content, session_id="esp8266", is_voice=False, clean_prompt=""):
    saved_facts = get_permanent_memory(session_id)
    mem_block = ""
    if saved_facts:
        mem_block = "\n\nPERMANENT LONG-TERM MEMORY (Never forget these facts):\n- " + "\n- ".join(saved_facts)

    chat = client.chats.create(
        model=get_active_model(),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT + mem_block,
            response_mime_type="application/json"
        ),
        history=load_history(session_id),
    )
    response = chat.send_message(message_content)

    raw_text = response.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    parsed = json.loads(raw_text)
    transcript = parsed.get("transcript", "").strip()

    if is_voice and transcript.lower().startswith("remember "):
        add_permanent_memory(transcript[9:].strip(), session_id)

    if not is_voice or transcript:
        save_history(chat, session_id, clean_user_text=transcript if is_voice else clean_prompt)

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
    return jsonify({
        "status": "Jana ESP8266 Programmable Logic API is running",
        "active_model": get_active_model()
    })

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    user_input = data.get("prompt") or data.get("text")
    session_id = data.get("session_id", "esp8266")
    hw_state = data.get("hw")

    if not user_input or not str(user_input).strip():
        return jsonify({"error": "Missing 'prompt' in JSON body"}), 400

    clean_text = str(user_input).strip()
    lower_text = clean_text.lower()

    if lower_text in ["clear", "reset"]:
        redis.delete(f"chat:{session_id}")
        return jsonify({
            "transcript": "",
            "reply": f"Chat cleared for '{session_id}'. Permanent memory kept.",
            "reads": [],
            "condition": None,
            "repeat_program": False,
            "steps": []
        })

    if lower_text in ["forget all", "clear permanent memory"]:
        redis.delete(f"mem:{session_id}")
        return jsonify({
            "transcript": "",
            "reply": f"Permanent memory wiped for '{session_id}'.",
            "reads": [],
            "condition": None,
            "repeat_program": False,
            "steps": []
        })

    if lower_text.startswith("remember "):
        fact = clean_text[9:].strip()
        add_permanent_memory(fact, session_id)

    enriched_prompt = clean_text
    if hw_state:
        enriched_prompt += f"\n[Live ESP8266 Hardware State: {json.dumps(hw_state)}]"

    try:
        return jsonify(run_ai_pipeline(enriched_prompt, session_id, is_voice=False, clean_prompt=clean_text))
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
            result["reply"] = f"Chat cleared for '{session_id}'."

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/history", methods=["GET"])
def get_history():
    session_id = request.args.get("session_id", "esp8266")
    try:
        raw = redis.get(f"chat:{session_id}")
        items = json.loads(raw) if isinstance(raw, str) else (raw or [])
        perm = get_permanent_memory(session_id)
        return jsonify({
            "redis_connected": True,
            "session_id": session_id,
            "permanent_memory": perm,
            "saved_messages": len(items),
            "history": items
        })
    except Exception as e:
        return jsonify({"redis_connected": False, "error": str(e)}), 500

@app.route("/reset", methods=["POST"])
def reset():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id", "esp8266")
    redis.delete(f"chat:{session_id}")
    return jsonify({"status": f"Chat history cleared for '{session_id}'"})

@app.route("/models", methods=["GET"])
def list_models():
    names = [m.name for m in client.models.list() if "gemini" in m.name]
    return jsonify({"available_models": names})

if __name__ == "__main__":
    app.run(debug=True)
