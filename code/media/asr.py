import datetime
from pathlib import Path
from typing import TypedDict

from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

import cache
import config
import rate_limit
from runtime_logging import get_logger


class AsrResult(TypedDict):
    transcript: str
    language: str


_client: "Groq | None" = None
logger = get_logger(__name__)


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=config.GROQ_API_KEY)
    return _client


@retry(
    stop=stop_after_attempt(config.API_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=config.API_RETRY_MIN_WAIT_S, max=config.API_RETRY_MAX_WAIT_S),
)
def _call_groq_whisper(file_name: str, audio_bytes: bytes) -> dict:
    client = _get_client()
    rate_limit.wait_for_slot("groq", "Groq ASR call")
    transcription = client.audio.transcriptions.create(
        model=config.GROQ_ASR_MODEL,
        file=(file_name, audio_bytes),
        response_format="verbose_json",
        temperature=0,
    )
    return {"transcript": transcription.text or "", "language": getattr(transcription, "language", "") or ""}


def extract_audio(file_path: Path) -> AsrResult:
    """Stage 1 (voice notes). Cached on the audio file's own bytes."""
    audio_bytes = file_path.read_bytes()
    key = cache.hash_bytes(audio_bytes + b"|asr_prompt_v1")

    cached = cache.cache_get("asr", key)
    if cached is not None:
        logger.info("ASR cache hit for %s", file_path.name)
        return AsrResult(transcript=cached.get("transcript", ""), language=cached.get("language", ""))

    try:
        logger.info("Calling Groq ASR for %s with model=%s", file_path.name, config.GROQ_ASR_MODEL)
        raw = _call_groq_whisper(file_path.name, audio_bytes)
    except Exception:
        logger.exception("Groq ASR failed for %s", file_path.name)
        return AsrResult(transcript="", language="")

    result: AsrResult = {"transcript": raw.get("transcript", "") or "", "language": raw.get("language", "") or ""}
    cache.cache_set(
        "asr", key, {**result, "cached_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    )
    return result
