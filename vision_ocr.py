import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

VISION_MODEL = "gemini-2.5-flash"

OCR_PROMPT = (
    "Extract only the exact ingredients list, nutrition facts, and allergen text "
    "printed on this food packet image. Return plain text only without commentary."
)


def extract_label_text(image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")

    clean_mime = (mime_type or "image/jpeg").strip().lower()
    if clean_mime == "image/jpg":
        clean_mime = "image/jpeg"

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=VISION_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=clean_mime),
            OCR_PROMPT,
        ],
    )
    return (response.text or "").strip()