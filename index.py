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
Pin mapping on NodeMCU ESP8266:
- General-purpose Digital / PWM / Servo / Sensor pins: D0=16, D1=5, D2=4, D4=2, D5=14, D6=12, D7=13, D8=15 (Never touch GPIO 0; D0/16 cannot do PWM or Servo).
- When MFRC522 RFID is connected: D5(14)=SCK, D6(12)=MISO, D7(13)=MOSI, D8(15)=SDA/SS, D0(16)=RST; remaining free pins are D1(5), D2(4), D4(2), and A0(17).
- Analog input pin: A0=17 (reads 0 to 1023).

Always respond ONLY with valid JSON in this exact format (no markdown backticks):
{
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
1. "reads": List of immediate sensor/pin reads requested right now:
   - Digital pin: {"type": "digital", "pin": GPIO_NUM}
   - Analog A0: {"type": "analog", "pin": 17}
   - DHT11 temp/humidity: {"type": "dht11", "pin": DATA_GPIO}
   - Ultrasonic distance (cm): {"type": "ultrasonic", "trig": TRIG_GPIO, "echo": ECHO_GPIO}
   - RFID card scan: {"type": "rfid"}
2. "condition": null if unconditional, OR a dynamic trigger object:
   - Digital: {"type": "digital", "pin": GPIO_NUM, "op": "==", "value": 0 or 1}
   - Analog A0: {"type": "analog", "pin": 17, "op": ">" or "<", "value": 0..1023}
   - DHT11 temp (°C): {"type": "dht_temp", "pin": DATA_GPIO, "op": ">" or "<", "value": NUM}
   - DHT11 humidity (%): {"type": "dht_hum", "pin": DATA_GPIO, "op": ">" or "<", "value": NUM}
   - Ultrasonic (cm): {"type": "ultrasonic", "trig": TRIG_GPIO, "echo": ECHO_GPIO, "op": "<" or ">", "value": NUM}
   - RFID scan: {"type": "rfid", "uid": "ANY"} (or uppercase hex UID without spaces like "A1B2C3D4" if user specifies a card ID)
3. "steps": Array of sequential stages (up to 32 steps):
   - "wait": delay in milliseconds per repeat (e.g., 100).
   - "repeat": how many times to repeat this step before moving to the next step (default 1).
     * Blink math rule: To blink a pin for T seconds at D ms delay, set mode="toggle", wait=D, repeat=int((T*1000)/D), and add a follow-up step (wait=0, repeat=1) setting that pin to digital value=0 before starting the next pin.
   - "actions":
     * mode="digital": value=1 (ON/HIGH) or 0 (OFF/LOW)
     * mode="pwm": value=0..255 (brightness/speed)
     * mode="toggle": flips pin state each repeat
     * mode="servo": value=0..180 (servo angle in degrees)
4. "repeat_program": true if the whole sequence loops forever; false if it runs once (or once per condition trigger).
5. To stop/turn off everything: reads=[], condition=null, repeat_program=false, 1 step setting [16, 5, 4, 2, 14, 12, 13, 15] to digital value=0.
6. For normal chat questions: answer naturally in "reply", reads=[], condition=null, repeat_program=false, steps=[].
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
            "reads": [],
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
            "reads": parsed.get("reads", []),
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
