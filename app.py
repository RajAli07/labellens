import io
import os
import json
import re

from flask import Flask, jsonify, render_template, request
from groq import Groq
from PIL import Image, ImageOps, UnidentifiedImageError

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
TEXT_MODEL = "openai/gpt-oss-120b"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
GOALS = {
    "General Wellness",
    "Diabetes / Low Sugar",
    "Weight Loss",
    "Gym & High Protein",
    "Heart Health / Low Sodium",
}
REQUIRED_KEYS = [
    "product_category",
    "health_score",
    "verdict_title",
    "verdict_reason",
    "ingredients",
    "red_flags",
    "healthier_alternatives",
]
RISK_LEVELS = {"safe": "Safe", "moderate": "Moderate", "avoid": "Avoid"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

client = Groq(api_key=GROQ_API_KEY)

PROMPT = """You are a food-label analyst and clinical nutrition educator.
Analyze the food product label or ingredient list provided and judge it for this health goal: "{goal}".

Return ONLY a JSON object with exactly these keys:
{{
  "product_category": string,
  "health_score": integer from 0 to 100 (100 = excellent for the stated goal),
  "verdict_title": short headline tailored to the goal,
  "verdict_reason": 2-3 plain-English sentences explaining the verdict for the goal,
  "ingredients": [
    {{
      "name": string,
      "decoded_purpose": plain-English explanation of what it is and why it is added,
      "risk_level": "Safe" | "Moderate" | "Avoid" (judged for the goal),
      "short_note": one short sentence of practical context
    }}
  ],
  "red_flags": [strings: hidden sugars under other names, E-numbers, palm oil, high sodium, trans fats, artificial colours or sweeteners],
  "healthier_alternatives": [2 to 3 practical Indian or everyday food swaps, each a short sentence]
}}

Rules:
- List every ingredient in label order, decode E-numbers and chemical names.
- If nutrition facts are visible, use them in your reasoning.
- If the input is not a food label or ingredient list, still return the JSON with health_score 0, product_category "Unrecognized", an empty ingredients list and a verdict_reason asking for a clearer input.
- No markdown, no text outside the JSON."""


def clean_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise
        return json.loads(text[start : end + 1])


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Response was not a JSON object")
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError("Missing keys: " + ", ".join(missing))
    try:
        score = int(round(float(data["health_score"])))
    except (TypeError, ValueError):
        raise ValueError("health_score is not a number")
    data["health_score"] = max(0, min(100, score))
    for key in ("product_category", "verdict_title", "verdict_reason"):
        data[key] = str(data[key]).strip()
    cleaned = []
    for item in data["ingredients"] or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        risk = RISK_LEVELS.get(str(item.get("risk_level", "")).strip().lower(), "Moderate")
        cleaned.append(
            {
                "name": str(item["name"]).strip(),
                "decoded_purpose": str(item.get("decoded_purpose", "")).strip(),
                "risk_level": risk,
                "short_note": str(item.get("short_note", "")).strip(),
            }
        )
    data["ingredients"] = cleaned
    data["red_flags"] = [str(x).strip() for x in (data["red_flags"] or []) if str(x).strip()]
    data["healthier_alternatives"] = [
        str(x).strip() for x in (data["healthier_alternatives"] or []) if str(x).strip()
    ][:3]
    return data


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is larger than 10 MB. Upload a smaller photo."), 413


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    goal = (request.form.get("health_goal") or "General Wellness").strip()
    if goal not in GOALS:
        goal = "General Wellness"
    text = (request.form.get("ingredients_text") or "").strip()
    upload = request.files.get("image")
    has_image = upload is not None and upload.filename != ""

    if not has_image and not text:
        return jsonify(error="Add a label photo or paste an ingredient list."), 400
    if len(text) > 8000:
        return jsonify(error="Ingredient text is too long. Keep it under 8,000 characters."), 400

    prompt = PROMPT.format(goal=goal)

    if has_image:
        try:
            raw = upload.read()
            image = Image.open(io.BytesIO(raw))
            ImageOps.exif_transpose(image).convert("RGB")
        except (UnidentifiedImageError, OSError):
            return jsonify(error="That file is not a readable image. Use a JPG, PNG or WebP photo."), 400
        return jsonify(error="No vision model is available on this Groq account. Paste the ingredients text instead."), 400

    contents = prompt + "\n\nIngredient list:\n" + text

    try:
        completion = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": contents}],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        raw_text = completion.choices[0].message.content or ""
        data = validate(clean_json(raw_text))
    except (json.JSONDecodeError, ValueError):
        return jsonify(error="The analysis came back in an unexpected format. Try again."), 502
    except Exception as exc:
        print("GROQ ERROR:", type(exc).__name__, exc)
        message = str(exc).lower()
        if "api key" in message or "invalid_api_key" in message or "401" in message or "403" in message:
            return jsonify(error="The Groq API key was rejected. Check GROQ_API_KEY in app.py."), 502
        if "rate" in message or "429" in message or "quota" in message:
            return jsonify(error="Groq rate limit reached. Wait a minute and try again."), 429
        return jsonify(error=f"{type(exc).__name__}: {exc}"), 502

    data["health_goal"] = goal
    return jsonify(data)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
cat <<'EOF' > app.py
import io
import json
import re

from flask import Flask, jsonify, render_template, request
from groq import Groq
from PIL import Image, ImageOps, UnidentifiedImageError

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
TEXT_MODEL = "openai/gpt-oss-120b"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
GOALS = {
    "General Wellness",
    "Diabetes / Low Sugar",
    "Weight Loss",
    "Gym & High Protein",
    "Heart Health / Low Sodium",
}
REQUIRED_KEYS = [
    "product_category",
    "health_score",
    "verdict_title",
    "verdict_reason",
    "ingredients",
    "red_flags",
    "healthier_alternatives",
]
RISK_LEVELS = {"safe": "Safe", "moderate": "Moderate", "avoid": "Avoid"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

client = Groq(api_key=GROQ_API_KEY)

PROMPT = """You are a food-label analyst and clinical nutrition educator.
Analyze the food product label or ingredient list provided and judge it for this health goal: "{goal}".

Return ONLY a JSON object with exactly these keys:
{{
  "product_category": string,
  "health_score": integer from 0 to 100 (100 = excellent for the stated goal),
  "verdict_title": short headline tailored to the goal,
  "verdict_reason": 2-3 plain-English sentences explaining the verdict for the goal,
  "ingredients": [
    {{
      "name": string,
      "decoded_purpose": plain-English explanation of what it is and why it is added,
      "risk_level": "Safe" | "Moderate" | "Avoid" (judged for the goal),
      "short_note": one short sentence of practical context
    }}
  ],
  "red_flags": [strings: hidden sugars under other names, E-numbers, palm oil, high sodium, trans fats, artificial colours or sweeteners],
  "healthier_alternatives": [2 to 3 practical Indian or everyday food swaps, each a short sentence]
}}

Rules:
- List every ingredient in label order, decode E-numbers and chemical names.
- If nutrition facts are visible, use them in your reasoning.
- If the input is not a food label or ingredient list, still return the JSON with health_score 0, product_category "Unrecognized", an empty ingredients list and a verdict_reason asking for a clearer input.
- No markdown, no text outside the JSON."""


def clean_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise
        return json.loads(text[start : end + 1])


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Response was not a JSON object")
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError("Missing keys: " + ", ".join(missing))
    try:
        score = int(round(float(data["health_score"])))
    except (TypeError, ValueError):
        raise ValueError("health_score is not a number")
    data["health_score"] = max(0, min(100, score))
    for key in ("product_category", "verdict_title", "verdict_reason"):
        data[key] = str(data[key]).strip()
    cleaned = []
    for item in data["ingredients"] or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        risk = RISK_LEVELS.get(str(item.get("risk_level", "")).strip().lower(), "Moderate")
        cleaned.append(
            {
                "name": str(item["name"]).strip(),
                "decoded_purpose": str(item.get("decoded_purpose", "")).strip(),
                "risk_level": risk,
                "short_note": str(item.get("short_note", "")).strip(),
            }
        )
    data["ingredients"] = cleaned
    data["red_flags"] = [str(x).strip() for x in (data["red_flags"] or []) if str(x).strip()]
    data["healthier_alternatives"] = [
        str(x).strip() for x in (data["healthier_alternatives"] or []) if str(x).strip()
    ][:3]
    return data


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is larger than 10 MB. Upload a smaller photo."), 413


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    goal = (request.form.get("health_goal") or "General Wellness").strip()
    if goal not in GOALS:
        goal = "General Wellness"
    text = (request.form.get("ingredients_text") or "").strip()
    upload = request.files.get("image")
    has_image = upload is not None and upload.filename != ""

    if not has_image and not text:
        return jsonify(error="Add a label photo or paste an ingredient list."), 400
    if len(text) > 8000:
        return jsonify(error="Ingredient text is too long. Keep it under 8,000 characters."), 400

    prompt = PROMPT.format(goal=goal)

    if has_image:
        try:
            raw = upload.read()
            image = Image.open(io.BytesIO(raw))
            ImageOps.exif_transpose(image).convert("RGB")
        except (UnidentifiedImageError, OSError):
            return jsonify(error="That file is not a readable image. Use a JPG, PNG or WebP photo."), 400
        return jsonify(error="No vision model is available on this Groq account. Paste the ingredients text instead."), 400

    contents = prompt + "\n\nIngredient list:\n" + text

    try:
        completion = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": contents}],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        raw_text = completion.choices[0].message.content or ""
        data = validate(clean_json(raw_text))
    except (json.JSONDecodeError, ValueError):
        return jsonify(error="The analysis came back in an unexpected format. Try again."), 502
    except Exception as exc:
        print("GROQ ERROR:", type(exc).__name__, exc)
        message = str(exc).lower()
        if "api key" in message or "invalid_api_key" in message or "401" in message or "403" in message:
            return jsonify(error="The Groq API key was rejected. Check GROQ_API_KEY in app.py."), 502
        if "rate" in message or "429" in message or "quota" in message:
            return jsonify(error="Groq rate limit reached. Wait a minute and try again."), 429
        return jsonify(error=f"{type(exc).__name__}: {exc}"), 502

    data["health_goal"] = goal
    return jsonify(data)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
