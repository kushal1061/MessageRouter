import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
CACHE_DIR = CODE_DIR / ".cache"
LOGS_DIR = CODE_DIR / "logs"
PROMPTS_DIR = CODE_DIR / "prompts"

for _sub in ("ocr", "asr", "embeddings", "llm_decisions"):
    (CACHE_DIR / _sub).mkdir(parents=True, exist_ok=True)

LOGS_DIR.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
BEDROCK_BEARER_TOKEN = os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "")
AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
AWS_SESSION_TOKEN = os.environ.get("AWS_SESSION_TOKEN", "")
BEDROCK_REGION = os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"

# Model names verified against this project's actual free-tier quota on 2026-08-02
# (see decisions.md ADR-006) — override via .env without touching code.
# gemini-2.0-flash and text-embedding-004 (the original plan defaults) both returned
# 429 limit:0 / 404 on this key's free tier; gemini-flash-latest and gemini-embedding-001
# are the models that actually work.
GEMINI_VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", "gemini-flash-latest")
GEMINI_EMBEDDING_MODEL = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
BEDROCK_DECISION_MODEL = os.environ.get("BEDROCK_DECISION_MODEL", "meta.llama3-70b-instruct-v1:0")
GROQ_ASR_MODEL = os.environ.get("GROQ_ASR_MODEL", "whisper-large-v3")
GEMINI_MIN_INTERVAL_S = float(os.environ.get("GEMINI_MIN_INTERVAL_S", "6.5"))
GROQ_MIN_INTERVAL_S = float(os.environ.get("GROQ_MIN_INTERVAL_S", "8.0"))
BEDROCK_MIN_INTERVAL_S = float(os.environ.get("BEDROCK_MIN_INTERVAL_S", "0.0"))

ACTIONS = ("notify", "digest", "mute")
MESSAGE_TYPES = (
    "personal", "urgent", "event", "payment", "business_update",
    "promotion", "greeting", "forward", "spam", "scam", "unknown",
)

# Stage 3 rule-forced decisions and stage 6 fallback (decisions.md ADR-005 / ADR-003)
RULE_FORCED_CONFIDENCE = 0.90
FALLBACK_CONFIDENCE = 0.30

# Stage 6 confidence clamp bands per (evidence_tier, agreement) — decisions.md ADR-004/ADR-005
CONFIDENCE_BANDS = {
    ("metadata", True): (0.75, 0.92),
    ("metadata", False): (0.55, 0.75),
    ("semantic", True): (0.55, 0.75),
    ("semantic", False): (0.55, 0.75),
    ("none", True): (0.40, 0.65),
    ("none", False): (0.40, 0.65),
}

# Tier-2 semantic evidence acceptance: NOT a fixed cosine-similarity cutoff (decisions.md ADR-007).
# Empirical calibration against gemini-embedding-001 showed cosine similarity for genuinely
# UNRELATED real dataset text sits at 0.72-0.87 (median ~0.78) for this model/task_type — a fixed
# 0.72 threshold would accept nearly everything. Acceptance is instead relative: a candidate must
# beat the query's own corpus-similarity mean by this many standard deviations.
SEMANTIC_SIMILARITY_MIN_ZSCORE = 1.5

MAX_EVIDENCE_ITEMS = 5
MESSAGE_TEXT_SNIPPET_LEN = 200

# API retry policy (tenacity), free-tier rate limits on Groq/Gemini
API_MAX_ATTEMPTS = 5
API_RETRY_MIN_WAIT_S = 2
API_RETRY_MAX_WAIT_S = 30
