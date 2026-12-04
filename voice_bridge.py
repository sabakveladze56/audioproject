import json
import queue
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import serial
import sounddevice as sd
from vosk import Model, KaldiRecognizer

# Adjust these to match your setup if needed
SERIAL_URL = "rfc2217://localhost:4000"
BAUD_RATE = 115200
MODEL_PATH = "model"
SAMPLE_RATE = 16000
BLOCK_SIZE = 800            # 50 ms at 16 kHz
MIC_DEVICE = 1              # index with the highest peak in find_mic.py (None = system default)

# Clap detection tuning
CLAP_THRESHOLD = 0.12      # lower it (e.g. 0.08) if [level] lines show quieter claps
CLAP_COOLDOWN_SEC = 0.12
DOUBLE_CLAP_WINDOW_SEC = 1.0
DEBUG_LEVELS = True         # prints loud blocks so you can tune CLAP_THRESHOLD

# Web frontend
WEB_HOST = "127.0.0.1"
WEB_PORT = 8000
WEB_DIR = Path(__file__).parent
WEB_ALLOWED_COMMANDS = {"ON", "OFF", "DIM", "BRIGHT", "MODE:CLAP", "MODE:VOICE"}

LAMP_DUTY = {"OFF": 0, "DIM": 64, "BRIGHT": 255}

audio_queue: queue.Queue[bytes] = queue.Queue()
web_commands: queue.Queue[str] = queue.Queue()  # filled by the web thread, drained by main()
lamp_is_on = False
last_clap_time = 0.0
clap_count = 0
was_loud = False

# State shared with the web thread (always access under state_lock)
state_lock = threading.Lock()
state = {
    "connected": False,
    "mode": None,        # "CLAP" | "VOICE" | None until the ESP32 reports it
    "lamp": "OFF",       # "OFF" | "DIM" | "BRIGHT"
    "duty": 0,
    "last_heard": "",
    "log": deque(maxlen=25),
}


def log_event(source: str, text: str):
    print(f"[{source}] {text}")
    with state_lock:
        state["log"].appendleft(
            {"time": time.strftime("%H:%M:%S"), "source": source, "text": text}
        )


def snapshot() -> dict:
    with state_lock:
        return {**state, "log": list(state["log"])}


def get_mode() -> str | None:
    with state_lock:
        return state["mode"]


# ---------------------------------------------------------------- web server

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = WEB_DIR / "index.html"
            if page.exists():
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            else:
                self._json(404, {"error": f"{page} not found"})
        elif self.path == "/api/state":
            self._json(200, snapshot())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/command":
            self._json(404, {"error": "not found"})
            return
        # Requiring JSON blocks simple cross-site form posts from other web pages.
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            self._json(415, {"error": "send application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            cmd = str(body.get("cmd", "")).strip().upper()
        except (ValueError, AttributeError):
            self._json(400, {"error": "invalid JSON"})
            return
        if cmd not in WEB_ALLOWED_COMMANDS:
            self._json(400, {"error": f"unknown command '{cmd}'"})
            return
        web_commands.put(cmd)
        self._json(202, {"queued": cmd})


def start_web_server():
    server = ThreadingHTTPServer((WEB_HOST, WEB_PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Frontend running at http://{WEB_HOST}:{WEB_PORT}")


# ------------------------------------------------------------- audio / lamp

def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"[audio] {status}", file=sys.stderr)
    audio_queue.put((time.monotonic(), bytes(indata)))   # stamp at capture time


def is_clap(pcm_bytes: bytes) -> bool:
    if not pcm_bytes:
        return False
    # Convert 16-bit signed little-endian PCM to normalized peak amplitude [0.0, 1.0]
    samples = memoryview(pcm_bytes).cast("h")
    if not samples:
        return False
    peak = max(abs(s) for s in samples) / 32768.0
    if DEBUG_LEVELS and peak > 0.05:
        print(f"[level] {peak:.2f}")
    return peak >= CLAP_THRESHOLD


def map_voice_command(text: str) -> str | None:
    cleaned = text.strip().lower()
    if not cleaned or "[unk]" in cleaned:
        return None

    if "dim" in cleaned:
        return "DIM"
    if "bright" in cleaned or "full" in cleaned or "max" in cleaned:
        return "BRIGHT"
    if "turn on" in cleaned or cleaned == "on":
        return "ON"
    if "turn off" in cleaned or cleaned == "off":
        return "OFF"

    return None


def send_command(ser: serial.Serial, cmd: str, source: str):
    global lamp_is_on
    ser.write(f"{cmd}\n".encode("utf-8"))
    ser.flush()
    log_event(source, f"Sent: {cmd}")

    if cmd == "OFF":
        lamp_is_on = False
    elif cmd in ("ON", "DIM", "BRIGHT"):
        lamp_is_on = True


def reset_clap_state():
    global clap_count, was_loud
    clap_count = 0
    was_loud = False


def handle_serial_line(line: str) -> bool:
    """Update shared state from one ESP32 line. Returns True if the mode changed."""
    global lamp_is_on
    mode_changed = False

    if line.startswith("MODE:"):
        mode = line.split(":", 1)[1].strip()
        if mode in ("CLAP", "VOICE"):
            with state_lock:
                mode_changed = state["mode"] != mode
                state["mode"] = mode
            if mode_changed:
                if mode == "CLAP":
                    log_event("MODE", "Clap mode: 1 clap = on, 2 claps = off")
                else:
                    log_event("MODE", 'Voice mode: say "turn on", "turn off", "dim" or "bright"')
    elif line.startswith("ACK:"):
        label = line.split(":", 1)[1].strip()
        if label == "ON":
            label = "BRIGHT"
        if label in LAMP_DUTY:
            lamp_is_on = label != "OFF"
            with state_lock:
                state["lamp"] = label
                state["duty"] = LAMP_DUTY[label]
        log_event("ESP32", line)
    else:
        log_event("ESP32", line)

    return mode_changed


def read_serial_lines(ser: serial.Serial) -> bool:
    """Drain pending serial lines. Returns True if the mode changed."""
    mode_changed = False
    while ser.in_waiting > 0:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line and handle_serial_line(line):
            mode_changed = True
    return mode_changed


def flush_audio_queue():
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break


def main():
    global last_clap_time, clap_count, was_loud

    start_web_server()

    print(f"Loading Vosk model from '{MODEL_PATH}'...")
    model = Model(MODEL_PATH)
    recognizer = KaldiRecognizer(model, SAMPLE_RATE)

    print(f"Connecting to {SERIAL_URL}...")
    ser = serial.serial_for_url(SERIAL_URL, baudrate=BAUD_RATE, timeout=0.1)
    with state_lock:
        state["connected"] = True
    time.sleep(0.5)
    ser.write(b"MODE?\n")
    ser.flush()
    last_mode_query = time.monotonic()

    print("Waiting for the ESP32 to report its mode (Ctrl+C to stop)...")

    with sd.RawInputStream(
        device=MIC_DEVICE,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="int16",
        channels=1,
        callback=audio_callback,
    ):
        while True:
            if read_serial_lines(ser):
                reset_clap_state()
                flush_audio_queue()

            # Commands coming from the web UI
            while True:
                try:
                    web_cmd = web_commands.get_nowait()
                except queue.Empty:
                    break
                reset_clap_state()
                send_command(ser, web_cmd, "web")

            now = time.monotonic()
            current_mode = get_mode()

            # Keep asking until the sim answers (e.g. if Wokwi started after this script)
            if current_mode is None and (now - last_mode_query) >= 2.0:
                ser.write(b"MODE?\n")
                ser.flush()
                last_mode_query = now

            # Resolve the clap count once the double-clap window has passed:
            # 1 clap = ON, 2 or more claps = OFF
            if (
                current_mode == "CLAP"
                and clap_count > 0
                and (now - last_clap_time) >= DOUBLE_CLAP_WINDOW_SEC
            ):
                send_command(ser, "ON" if clap_count == 1 else "OFF", "clap")
                clap_count = 0

            try:
                _, data = audio_queue.get(timeout=0.05)
            except queue.Empty:
                continue
                  
            if current_mode == "CLAP":
                    now = time.monotonic()
                    loud = is_clap(data)
                    # Count only the rising edge so one clap's decay isn't counted twice
                    if loud and not was_loud and (now - last_clap_time) >= CLAP_COOLDOWN_SEC:
                          last_clap_time = now
                          clap_count += 1
                    was_loud = loud
                 

            elif current_mode == "VOICE":
                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text = result.get("text", "")
                    if text:
                        with state_lock:
                            state["last_heard"] = text
                        log_event("VOICE", f"Heard: '{text}'")
                        cmd = map_voice_command(text)
                        if cmd:
                            send_command(ser, cmd, "voice")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting.")