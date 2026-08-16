import threading
import time

import config
from runtime_logging import get_logger

logger = get_logger(__name__)

_LOCK = threading.Lock()
_LAST_CALL_AT = {
    "gemini": 0.0,
    "groq": 0.0,
    "bedrock": 0.0,
}
_MIN_INTERVALS = {
    "gemini": config.GEMINI_MIN_INTERVAL_S,
    "groq": config.GROQ_MIN_INTERVAL_S,
    "bedrock": config.BEDROCK_MIN_INTERVAL_S,
}


def wait_for_slot(provider: str, reason: str) -> None:
    min_interval = _MIN_INTERVALS.get(provider, 0.0)
    if min_interval <= 0:
        return

    with _LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_CALL_AT.get(provider, 0.0)
        remaining = min_interval - elapsed
        if remaining > 0:
            logger.info(
                "Throttling %s for %.2fs before %s",
                provider,
                remaining,
                reason,
            )
            time.sleep(remaining)
        _LAST_CALL_AT[provider] = time.monotonic()
