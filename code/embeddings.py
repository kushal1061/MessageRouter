import datetime
from typing import List

import numpy as np
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

import cache
import config
import rate_limit
from runtime_logging import get_logger

_client: "genai.Client | None" = None
_BATCH_SIZE = 50  # keeps individual embed_content calls small and within free-tier payload limits
logger = get_logger(__name__)


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def _normalize(text: str) -> str:
    return " ".join((text or "").split()).strip().lower()


def _cache_key(normalized_text: str) -> str:
    return cache.hash_text(normalized_text + "|" + config.GEMINI_EMBEDDING_MODEL + "|v1")


@retry(
    stop=stop_after_attempt(config.API_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=config.API_RETRY_MIN_WAIT_S, max=config.API_RETRY_MAX_WAIT_S),
)
def _call_embed_batch(texts: List[str]) -> List[List[float]]:
    client = _get_client()
    rate_limit.wait_for_slot("gemini", f"Gemini embeddings batch ({len(texts)} texts)")
    response = client.models.embed_content(
        model=config.GEMINI_EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
    )
    return [list(e.values) for e in response.embeddings]


def embed_text(text: str) -> List[float]:
    """Single-text embedding (used for the incoming message at query time), cache-first."""
    normalized = _normalize(text)
    if not normalized:
        return []
    key = _cache_key(normalized)
    cached = cache.cache_get("embeddings", key)
    if cached is not None:
        logger.info("Embedding cache hit for single-text request")
        return cached.get("vector", [])
    try:
        logger.info("Calling Gemini embeddings for single-text request with model=%s", config.GEMINI_EMBEDDING_MODEL)
        vector = _call_embed_batch([normalized])[0]
    except Exception:  # noqa: BLE001 - safe fallback, never crash the pipeline over one embedding call
        logger.exception("Gemini embeddings failed for single-text request")
        return []
    cache.cache_set(
        "embeddings",
        key,
        {
            "vector": vector,
            "model": config.GEMINI_EMBEDDING_MODEL,
            "cached_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
    )
    return vector


def embed_texts_bulk(texts: List[str]) -> List[List[float]]:
    """Batch embedding for pre-computing a corpus (e.g. all message_history rows) with far
    fewer API calls than one-at-a-time. Cache-first per text; only cache misses are sent to
    the API, batched in groups of _BATCH_SIZE."""
    normalized_list = [_normalize(t) for t in texts]
    results: List[List[float]] = [[] for _ in texts]

    to_fetch_indices: List[int] = []
    to_fetch_texts: List[str] = []
    for i, norm in enumerate(normalized_list):
        if not norm:
            continue
        cached = cache.cache_get("embeddings", _cache_key(norm))
        if cached is not None:
            results[i] = cached.get("vector", [])
        else:
            to_fetch_indices.append(i)
            to_fetch_texts.append(norm)

    for start in range(0, len(to_fetch_texts), _BATCH_SIZE):
        batch_texts = to_fetch_texts[start : start + _BATCH_SIZE]
        batch_indices = to_fetch_indices[start : start + _BATCH_SIZE]
        try:
            logger.info(
                "Calling Gemini embeddings batch size=%s with model=%s",
                len(batch_texts),
                config.GEMINI_EMBEDDING_MODEL,
            )
            vectors = _call_embed_batch(batch_texts)
        except Exception:  # noqa: BLE001 - skip this batch, leave those results empty
            logger.exception("Gemini embeddings failed for batch size=%s", len(batch_texts))
            continue
        for idx, norm, vector in zip(batch_indices, batch_texts, vectors):
            results[idx] = vector
            cache.cache_set(
                "embeddings",
                _cache_key(norm),
                {
                    "vector": vector,
                    "model": config.GEMINI_EMBEDDING_MODEL,
                    "cached_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                },
            )

    return results


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    va, vb = np.array(a), np.array(b)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)
