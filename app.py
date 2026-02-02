from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os, io, time, uuid, pathlib, requests
from werkzeug.utils import secure_filename
from datetime import datetime

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)  # easy local dev

# -------------------- CONFIG --------------------
HF_TOKEN = os.getenv("HF_TOKEN", "")  # put your hf_*** token in env
TEXT2IMG_MODEL = os.getenv("HF_TEXT2IMG", "black-forest-labs/FLUX.1-schnell")
IMG2IMG_MODEL  = os.getenv("HF_IMG2IMG",  "black-forest-labs/FLUX.1-Kontext-dev")

# where we save generated images
GEN_DIR = pathlib.Path("static/generated")
GEN_DIR.mkdir(parents=True, exist_ok=True)

# upload constraints
MAX_UPLOAD_MB = 10
ALLOWED_EXTS = {"png", "jpg", "jpeg", "webp"}

# simple in-memory history (server-side)
HISTORY = []            # list of dicts
HISTORY_MAX = 100       # cap to avoid runaway memory


# -------------------- HELPERS --------------------
def error(msg, code=400):
    return jsonify(ok=False, error=msg), code

def save_bytes(img_bytes: bytes, ext="png") -> str:
    """Save image bytes to /static/generated and return a URL path."""
    name = f"{uuid.uuid4().hex}.{ext}"
    (GEN_DIR / name).write_bytes(img_bytes)
    return f"/static/generated/{name}"

def clean_int(val, default=None, lo=None, hi=None):
    try:
        n = int(val)
        if lo is not None and n < lo: n = lo
        if hi is not None and n > hi: n = hi
        return n
    except Exception:
        return default

def allowed_file(filename: str) -> bool:
    if not filename or "." not in filename:
        return False
    return filename.rsplit(".", 1)[-1].lower() in ALLOWED_EXTS

def record_history(item: dict):
    """Store a compact record in server-side history."""
    item["id"] = int(time.time() * 1000)
    item["ts"] = datetime.utcnow().isoformat() + "Z"
    HISTORY.insert(0, item)
    # trim
    if len(HISTORY) > HISTORY_MAX:
        del HISTORY[HISTORY_MAX:]


# -------------------- ROUTES --------------------
@app.get("/")
def home():
    return render_template("index.html")

@app.get("/api/health")
def health():
    return jsonify(ok=True, text2img=TEXT2IMG_MODEL, img2img=IMG2IMG_MODEL, has_token=bool(HF_TOKEN))

@app.get("/api/history")
def get_history():
    return jsonify(ok=True, items=HISTORY)

@app.post("/api/history/clear")
def clear_history():
    HISTORY.clear()
    return jsonify(ok=True)


@app.post("/api/generate")
def generate():
    """
    - Prompt only  -> TEXT2IMG_MODEL (image/png response)
    - Prompt+image -> IMG2IMG_MODEL  (multipart form with file + 'inputs' text)
    Optional controls (pass as form fields):
      negative_prompt, width, height, steps, guidance, strength, seed
    """
    if not HF_TOKEN:
        return error("HF_TOKEN missing. Create one at huggingface.co/settings/tokens and set env var.", 401)

    prompt = (request.form.get("prompt") or "").strip()
    if not prompt:
        return error("Please enter a prompt.", 400)

    # extra controls (all optional)
    negative_prompt = request.form.get("negative_prompt") or None
    width  = clean_int(request.form.get("width"),  default=None, lo=256, hi=1536)
    height = clean_int(request.form.get("height"), default=None, lo=256, hi=1536)
    steps = clean_int(request.form.get("steps"), default=None, lo=1, hi=60)
    guidance = clean_int(request.form.get("guidance"), default=None, lo=0, hi=30)
    strength = request.form.get("strength")
    try:
        strength = float(strength) if strength is not None else None
        if strength is not None:
            strength = max(0.0, min(1.0, strength))
    except Exception:
        strength = None
    seed = clean_int(request.form.get("seed"), default=None, lo=0)

    # Build common payload “parameters” for models that support them
    # (many HF pipelines ignore unknown keys, so this is safe)
    parameters = {}
    if negative_prompt: parameters["negative_prompt"] = negative_prompt
    if width:  parameters["width"]  = width
    if height: parameters["height"] = height
    if steps:  parameters["num_inference_steps"] = steps
    if guidance is not None: parameters["guidance_scale"] = guidance
    if strength is not None: parameters["strength"] = strength
    if seed is not None: parameters["seed"] = seed

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}

    file = request.files.get("image")
    t0 = time.time()
    try:
        if file and file.filename:
            # ---------- Prompt + Image (img2img) ----------
            if not allowed_file(file.filename):
                return error("Only png, jpg, jpeg, webp are allowed.", 400)

            file.seek(0, io.SEEK_END)
            size_mb = file.tell() / (1024 * 1024)
            file.seek(0)
            if size_mb > MAX_UPLOAD_MB:
                return error(f"Image too large (> {MAX_UPLOAD_MB} MB).", 400)

            api_url = f"https://api-inference.huggingface.co/models/{IMG2IMG_MODEL}"

            # some pipelines accept 'parameters' as JSON string in data; many accept just 'inputs'
            data = {"inputs": prompt}
            if parameters:
                # send extra settings as JSON string under 'parameters'
                # if pipeline ignores it, no harm
                import json
                data["parameters"] = json.dumps(parameters)

            files = {
                "image": (secure_filename(file.filename) or "input.png",
                          file.stream,
                          file.mimetype or "image/png")
            }

            resp = requests.post(api_url, headers=headers, data=data, files=files, timeout=180)
            if resp.status_code != 200 or not resp.content:
                # often an error JSON comes back
                try:
                    return error(f"HF img2img error {resp.status_code}: {resp.json()}", 502)
                except Exception:
                    return error(f"HF img2img error {resp.status_code}.", 502)

            url = save_bytes(resp.content, ext="png")
            dur = int((time.time() - t0) * 1000)

            record_history({
                "kind": "img2img",
                "model": IMG2IMG_MODEL,
                "prompt": prompt,
                "url": url,
                "duration_ms": dur
            })

            return jsonify(ok=True, url=url, model=IMG2IMG_MODEL, duration_ms=dur)

        else:
            # ---------- Prompt only (text2img) ----------
            api_url = f"https://api-inference.huggingface.co/models/{TEXT2IMG_MODEL}"
            headers2 = {**headers, "Accept": "image/png"}
            payload = {"inputs": prompt}
            if parameters:
                payload["parameters"] = parameters

            resp = requests.post(api_url, headers=headers2, json=payload, timeout=180)

            # Cold starts are common
            if resp.status_code == 503:
                time.sleep(3)
                resp = requests.post(api_url, headers=headers2, json=payload, timeout=180)

            if resp.status_code != 200 or not resp.content:
                try:
                    return error(f"HF text2img error {resp.status_code}: {resp.json()}", 502)
                except Exception:
                    return error(f"HF text2img error {resp.status_code}.", 502)

            url = save_bytes(resp.content, ext="png")
            dur = int((time.time() - t0) * 1000)

            record_history({
                "kind": "text2img",
                "model": TEXT2IMG_MODEL,
                "prompt": prompt,
                "url": url,
                "duration_ms": dur
            })

            return jsonify(ok=True, url=url, model=TEXT2IMG_MODEL, duration_ms=dur)

    except requests.exceptions.RequestException as e:
        return error(f"Network error: {e}", 502)
    except Exception as e:
        return error(str(e), 500)


if __name__ == "__main__":
    # Dev server (use a real WSGI server in prod)
    app.run(host="0.0.0.0", port=5000, debug=True)
