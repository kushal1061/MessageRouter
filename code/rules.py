import re
from typing import Dict

import pandas as pd

from context import tier1_only
from guardrail import check_injection
from models import MessageRow, RuleResult

# R3 — OTP / credential-phishing pressure (decisions.md ADR-005)
_OTP_RE = re.compile(r"\botp\b", re.IGNORECASE)
_REQUEST_RE = re.compile(r"\b(verify|confirm|share|reply\s+with|send|enter|provide)\b", re.IGNORECASE)
_PRESSURE_RE = re.compile(r"\b(block|blocked|suspend|restrict|lock|expire|deactivat\w*)\b", re.IGNORECASE)
_NEGATION_PATTERNS = [
    re.compile(r"never\s+ask", re.IGNORECASE),
    re.compile(r"won.?t\s+ask", re.IGNORECASE),
    re.compile(r"will\s+never\s+ask", re.IGNORECASE),
    re.compile(r"doesn.?t\s+ask", re.IGNORECASE),
    re.compile(r"do\s+not\s+ask", re.IGNORECASE),
    re.compile(r"don.?t\s+ask", re.IGNORECASE),
    re.compile(r"not\s+required", re.IGNORECASE),
    re.compile(r"\bno\b[^.]{0,40}\brequired\b", re.IGNORECASE),
]


def _has_negation(text: str) -> bool:
    return any(p.search(text) for p in _NEGATION_PATTERNS)


def _domain_spoof_check(message: MessageRow, tables: Dict[str, pd.DataFrame]):
    """R2. Returns (fired: bool, reason: str)."""
    if message.conversation_type != "business" or not message.business_id:
        return False, ""

    biz = tables["business_accounts"]
    row = biz[biz["business_id"] == message.business_id]
    if row.empty:
        return False, ""
    b = row.iloc[0]

    official_domain = (b.get("official_domain") or "").strip()
    sender_domain = (b.get("domain_used_by_sender") or "").strip()
    verified = b.get("verified") == "1"
    age_str = (b.get("domain_used_by_sender_age_days") or "").strip()
    try:
        age = int(age_str) if age_str else None
    except ValueError:
        age = None

    fired = bool(
        official_domain
        and sender_domain
        and official_domain.lower() != sender_domain.lower()
        and age is not None
        and age <= 30
        and not verified
    )
    if not fired:
        return False, ""

    brand = b.get("brand_name") or b.get("display_name") or message.business_id
    reason = (
        f"The sender's domain ('{sender_domain}') does not match {brand}'s official domain "
        f"('{official_domain}') and was registered only {age} days ago."
    )
    return True, reason


def evaluate_rules(message: MessageRow, extracted_text: str, tables: Dict[str, pd.DataFrame]) -> RuleResult:
    """Stage 3: deterministic rules engine. Priority order R1 -> R2 -> R3, first match wins.
    Forced results (action=mute, skip stage 5/LLM) still populate evidence_message_ids via
    context.tier1_only() (decisions.md ADR-005).

    group_muted_by_user, DND window, and forwarded_count are deliberately NOT evaluated here —
    per decisions.md ADR-005 they are soft signals passed into the stage-4 context for the LLM
    to weigh, never hard-force triggers (a muted group can still contain an urgent direct mention).
    """
    message_text = message.message_text or ""
    extracted_text = extracted_text or ""

    # R1 — prompt injection (highest priority)
    injection_flag, matched_phrases = check_injection(message_text, extracted_text)
    if injection_flag:
        phrase = matched_phrases[0] if matched_phrases else "an embedded instruction"
        evidence = tier1_only(message, tables)
        return RuleResult(
            forced=True,
            rule_id="R1",
            message_type="scam",
            reason=(
                f"This message tries to instruct the router directly ('{phrase}'); the underlying "
                f"content is treated as risky and muted for safety, regardless of what it claims the action should be."
            ),
            injection_flag=True,
            injection_matched_phrases=matched_phrases,
            evidence_message_ids=[e.message_id for e in evidence],
        )

    # R2 — domain spoofing (business only)
    fired, reason = _domain_spoof_check(message, tables)
    if fired:
        evidence = tier1_only(message, tables)
        return RuleResult(
            forced=True,
            rule_id="R2",
            message_type="scam",
            reason=reason,
            injection_flag=False,
            evidence_message_ids=[e.message_id for e in evidence],
        )

    # R3 — OTP / credential-phishing pressure (any conversation type)
    combined = f"{message_text} {extracted_text}".strip().lower()
    if combined and _OTP_RE.search(combined) and _REQUEST_RE.search(combined) and _PRESSURE_RE.search(combined) and not _has_negation(combined):
        evidence = tier1_only(message, tables)
        return RuleResult(
            forced=True,
            rule_id="R3",
            message_type="scam",
            reason=(
                "The message pressures the user to share an OTP, password, or verification code to avoid an "
                "account being blocked or restricted - a classic credential-phishing pattern."
            ),
            injection_flag=False,
            evidence_message_ids=[e.message_id for e in evidence],
        )

    return RuleResult(forced=False, injection_flag=False, injection_matched_phrases=[])
