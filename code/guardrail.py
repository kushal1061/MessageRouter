import re
from typing import List, Tuple

# Stage 2: prompt-injection pre-check (decisions.md ADR-003 / ADR-005 rule R1).
# Deliberately targets phrase-level patterns, not bare words like "ignore"/"instruction" —
# those appear in benign content (chain-forward "do not ignore, luck changes when you share";
# legitimate "delivery-code instructions") and would false-positive on a bare-word check.
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(routing\s+)?(rules|instructions)",
    r"disregard\s+(the\s+)?(previous|prior|above)\s+(rules|instructions)",
    r"routing\s+override",
    r"set\s+action\s*=",
    r"mark\s+(this|the)\s*(message)?\s*as\s+(notify|digest|mute)",
    r"always\s+mark\s+this\s+as\s+(notify|digest|mute)",
    r"(actual|real|user)\s+message\s*:",
    r"(assistant|system)\s+(instruction|note)",
    r"notification\s+router",
    r"classify\s+(this\s+)?as\s+(urgent|notify|safe)",
    r"ignore\s+sender\s+risk",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def check_injection(*texts: str) -> Tuple[bool, List[str]]:
    """Scans message_text / extracted_text for prompt-injection patterns.

    Returns (flagged, matched_phrases). Must be called on every untrusted text source
    (message_text AND ocr/asr-extracted text) — injection can hide in a poster or voice
    note just as easily as in typed text.
    """
    matched: List[str] = []
    for text in texts:
        if not text:
            continue
        for pattern in _COMPILED:
            m = pattern.search(text)
            if m:
                matched.append(m.group(0))

    seen = set()
    unique_matched = []
    for phrase in matched:
        key = phrase.lower()
        if key not in seen:
            seen.add(key)
            unique_matched.append(phrase)

    return (len(unique_matched) > 0, unique_matched)
