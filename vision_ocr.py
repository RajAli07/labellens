import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

VISION_MODEL = "gemini-3.5-flash-lite"

OCR_PROMPT = (
    "Extract only the exact ingredients list, nutrition facts, and allergen text "
    "printed on this food packet image. Return plain text only without commentary."
)


def _clean_ocr_output(raw: str) -> str:
    cleaned = (raw or "").strip()
    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("503", "unavailable", "high demand", "429", "resource_exhausted"))


def _call_model(client: genai.Client, image_bytes: bytes, clean_mime: str) -> str:
    try:
        response = client.models.generate_content(
            model=VISION_MODEL,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=clean_mime),
                OCR_PROMPT,
            ],
        )
        return _clean_ocr_output(response.text or "")
    except Exception as exc:
        if "interactions" in str(exc).lower() or "not supported" in str(exc).lower():
            interaction = client.interactions.create(
                model=VISION_MODEL,
                input=[
                    {"type": "image", "data": image_bytes, "mime_type": clean_mime},
                    {"type": "text", "text": OCR_PROMPT},
                ],
            )
            return _clean_ocr_output(getattr(interaction, "output_text", "") or "")
        raise


def extract_label_text(image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")

    clean_mime = (mime_type or "image/jpeg").strip().lower()
    if clean_mime == "image/jpg":
        clean_mime = "image/jpeg"

    client = genai.Client(api_key=api_key)
    delays = (1.0, 2.0, 4.0)

    for attempt, delay in enumerate((*delays, None)):
        try:
            return _call_model(client, image_bytes, clean_mime)
        except Exception as exc:
            if delay is not None and _is_retryable_error(exc):
                time.sleep(delay)
                continue
            raise