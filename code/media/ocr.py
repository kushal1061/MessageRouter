import datetime
import json
import mimetypes
from pathlib import Path
from typing import TypedDict

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

import cache
import config
import rate_limit
from runtime_logging import get_logger


class OcrResult(TypedDict):
    extracted_text: str
    visual_description: str
    contains_qr_or_barcode: bool


_SYSTEM_PROMPT = (config.PROMPTS_DIR / "system_vision.txt").read_text(encoding="utf-8")
_client: "genai.Client | None" = None
logger = get_logger(__name__)


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


@retry(
    stop=stop_after_attempt(config.API_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=config.API_RETRY_MIN_WAIT_S, max=config.API_RETRY_MAX_WAIT_S),
)
def _call_gemini_vision(image_bytes: bytes, mime_type: str) -> dict:
    client = _get_client()
    rate_limit.wait_for_slot("gemini", "Gemini OCR call")
    response = client.models.generate_content(
        model=config.GEMINI_VISION_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            "Extract text and describe this WhatsApp image message. Output only the JSON object.",
        ],
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    return json.loads(response.text)


def extract_image(file_path: Path) -> OcrResult:
    """Stage 1 (images). Cached on the image file's own bytes (not media_id), so repeated
    images across messages (e.g. img_008 used by both msg_005 and msg_030) hit cache."""
    image_bytes = file_path.read_bytes()
    mime_type = mimetypes.guess_type(str(file_path))[0] or "image/jpeg"
    key = cache.hash_bytes(image_bytes + b"|ocr_prompt_v1")

    cached = cache.cache_get("ocr", key)
    if cached is not None:
        logger.info("OCR cache hit for %s", file_path.name)
        return OcrResult(
            extracted_text=cached.get("extracted_text", ""),
            visual_description=cached.get("visual_description", ""),
            contains_qr_or_barcode=cached.get("contains_qr_or_barcode", False),
        )

    try:
        logger.info("Calling Gemini OCR for %s with model=%s", file_path.name, config.GEMINI_VISION_MODEL)
        raw = _call_gemini_vision(image_bytes, mime_type)
    except Exception:  # noqa: BLE001 - safe fallback, never crash the pipeline on one image
        # Deliberately NOT cached: a failed call (bad model name, quota, transient outage)
        # must not be indistinguishable from a genuine "no text in this image" result, or
        # a later successful retry would keep replaying the stale failure forever.
        logger.exception("Gemini OCR failed for %s", file_path.name)
        return OcrResult(extracted_text="", visual_description="", contains_qr_or_barcode=False)

    result: OcrResult = {
        "extracted_text": str(raw.get("extracted_text", "") or ""),
        "visual_description": str(raw.get("visual_description", "") or ""),
        "contains_qr_or_barcode": bool(raw.get("contains_qr_or_barcode", False)),
    }
    cache.cache_set(
        "ocr", key, {**result, "cached_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    )
    return result
