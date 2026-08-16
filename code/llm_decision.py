import datetime
import json
import os
from typing import Any, Dict

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from tenacity import retry, stop_after_attempt, wait_exponential

import cache
import config
import rate_limit
from runtime_logging import get_logger

_client = None
logger = get_logger(__name__)

_SYSTEM_PROMPT_BASE = (config.PROMPTS_DIR / "system_decision.txt").read_text(encoding="utf-8")
_USER_TEMPLATE = (config.PROMPTS_DIR / "user_decision_template.txt").read_text(encoding="utf-8")
_FEW_SHOT_PATH = config.PROMPTS_DIR / "few_shot_examples.json"


def _load_few_shot_text() -> str:
    if not _FEW_SHOT_PATH.exists():
        return ""
    examples = json.loads(_FEW_SHOT_PATH.read_text(encoding="utf-8"))
    parts = []
    for ex in examples:
        parts.append(
            "Context:\n"
            + json.dumps(ex["context"], indent=2, ensure_ascii=False)
            + "\n\nOutput:\n"
            + json.dumps(ex["output"], ensure_ascii=False)
        )
    return "\n\n---\n\n".join(parts)


_SYSTEM_PROMPT = _SYSTEM_PROMPT_BASE + "\n" + _load_few_shot_text()
_SYSTEM_PROMPT_HASH = cache.hash_text(_SYSTEM_PROMPT)
_USER_TEMPLATE_HASH = cache.hash_text(_USER_TEMPLATE)


def _format_llama_prompt(user_content: str) -> str:
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{_SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
        f"{user_content}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    )


def _get_client():
    global _client
    if _client is None:
        client_kwargs = {"region_name": config.BEDROCK_REGION}
        if config.BEDROCK_BEARER_TOKEN:
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = config.BEDROCK_BEARER_TOKEN
        elif config.AWS_ACCESS_KEY_ID and config.AWS_SECRET_ACCESS_KEY:
            client_kwargs["aws_access_key_id"] = config.AWS_ACCESS_KEY_ID
            client_kwargs["aws_secret_access_key"] = config.AWS_SECRET_ACCESS_KEY
            if config.AWS_SESSION_TOKEN:
                client_kwargs["aws_session_token"] = config.AWS_SESSION_TOKEN
        _client = boto3.client("bedrock-runtime", **client_kwargs)
    return _client


@retry(
    stop=stop_after_attempt(config.API_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=config.API_RETRY_MIN_WAIT_S, max=config.API_RETRY_MAX_WAIT_S),
)
def _call_bedrock_decision(user_content: str) -> str:
    client = _get_client()
    rate_limit.wait_for_slot("bedrock", "Bedrock decision call")
    request = json.dumps(
        {
            "prompt": _format_llama_prompt(user_content),
            "temperature": 0.0,
            "top_p": 1.0,
            "max_gen_len": 700,
        }
    )
    response = client.invoke_model(
        modelId=config.BEDROCK_DECISION_MODEL,
        body=request,
        contentType="application/json",
        accept="application/json",
    )
    model_response = json.loads(response["body"].read())
    return model_response.get("generation", "") or "{}"


def decide(context: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 5. Returns the raw parsed JSON dict; schema/enum validation happens in stage 6
    (validation.py). An empty dict signals "no usable response" (API failure or bad JSON) and
    must be handled by stage 6's safe fallback, never trusted as-is."""
    context_for_prompt = {k: v for k, v in context.items() if not k.startswith("_")}
    context_json_pretty = json.dumps(context_for_prompt, indent=2, ensure_ascii=False)
    context_json_canonical = cache.canonical_json(context_for_prompt)

    key = cache.hash_text(
        context_json_canonical + "|" + _SYSTEM_PROMPT_HASH + "|" + _USER_TEMPLATE_HASH + "|" + config.BEDROCK_DECISION_MODEL
    )
    cached = cache.cache_get("llm_decisions", key)
    if cached is not None:
        logger.info("LLM cache hit for message %s", context_for_prompt.get("message_id", "unknown"))
        return cached.get("parsed", {})

    # str.replace, not .format()/f-string -- the JSON payload is full of { } that would
    # otherwise be misparsed as format placeholders.
    user_content = _USER_TEMPLATE.replace("<<<CONTEXT_JSON>>>", context_json_pretty)

    try:
        logger.info(
            "Calling Bedrock decision model for message %s with model=%s region=%s",
            context_for_prompt.get("message_id", "unknown"),
            config.BEDROCK_DECISION_MODEL,
            config.BEDROCK_REGION,
        )
        raw_text = _call_bedrock_decision(user_content)
        parsed = json.loads(raw_text)
    except (ClientError, BotoCoreError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        logger.exception("Bedrock decision failed for message %s", context_for_prompt.get("message_id", "unknown"))
        return {}

    cache.cache_set(
        "llm_decisions",
        key,
        {
            "parsed": parsed,
            "raw_response": raw_text,
            "model": config.BEDROCK_DECISION_MODEL,
            "cached_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
    )
    return parsed
