import statistics
from typing import Any, Dict, List

from pydantic import ValidationError

import config
from models import LLMDecision, Prediction, RuleResult
from runtime_logging import get_logger

logger = get_logger(__name__)


def _implied_label(outcome: Dict[str, Any]) -> str:
    if outcome.get("reported") or outcome.get("muted_after_message"):
        return "risk"
    if (outcome.get("opened") or outcome.get("replied")) and not outcome.get("reported") and not outcome.get("muted_after_message"):
        return "engaged"
    if not outcome.get("opened") and outcome.get("dismissed") and not outcome.get("reported") and not outcome.get("muted_after_message"):
        return "low_value"
    return "neutral"


def _agreement(action: str, evidence: List[Dict[str, Any]]) -> bool:
    """Does the chosen action point the same direction as the majority historical outcome
    of the top evidence rows? decisions.md ADR-004/ADR-005 confidence-calibration spec."""
    if not evidence:
        return False
    labels = [_implied_label(e["outcome"]) for e in evidence[: config.MAX_EVIDENCE_ITEMS]]
    majority_label = statistics.mode(labels)
    if action == "mute":
        return majority_label in {"risk", "low_value"}
    if action == "notify":
        return majority_label == "engaged"
    if action == "digest":
        return True  # digest is the lenient middle ground, always counts as agreement when evidence exists
    return False


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(max(value, lo), hi)


def calibrate_confidence(action: str, llm_confidence: float, evidence_tier: str, evidence: List[Dict[str, Any]]) -> float:
    agreement = _agreement(action, evidence)
    band = config.CONFIDENCE_BANDS.get((evidence_tier, agreement), (0.40, 0.65))
    return round(_clamp(llm_confidence, band[0], band[1]), 2)


def _safe_fallback(message_id: str) -> Prediction:
    """Stage 6 fallback for a validation failure. Never mute (unjustified) or notify (defeats
    the point of validation) -- digest is the deliberate safe middle, per decisions.md ADR-003."""
    return Prediction(
        message_id=message_id,
        action="digest",
        message_type="unknown",
        reason=(
            "Automated fallback: the system could not produce a validated decision for this "
            "message, defaulting to a safe low-priority action."
        ),
        confidence=config.FALLBACK_CONFIDENCE,
        evidence_message_ids="none",
    )


def validate_and_build_prediction(
    message_id: str,
    raw_llm_output: Dict[str, Any],
    context_evidence: List[Dict[str, Any]],
    evidence_tier: str,
) -> Prediction:
    """Stage 6. Validates the raw LLM JSON against the schema/enum, clamps
    evidence_message_ids to only ids that were actually present in the provided context
    (never trust the model's own ids blindly), and calibrates confidence. Falls back to a
    safe default on any validation failure."""
    try:
        decision = LLMDecision(**raw_llm_output)
    except (ValidationError, TypeError):
        logger.warning("Stage 6 fallback for %s due to invalid LLM output: %r", message_id, raw_llm_output)
        return _safe_fallback(message_id)

    valid_evidence_ids = {e["message_id"] for e in context_evidence}
    filtered_evidence_ids = [eid for eid in decision.evidence_message_ids if eid in valid_evidence_ids]

    confidence = calibrate_confidence(decision.action, decision.confidence, evidence_tier, context_evidence)

    return Prediction(
        message_id=message_id,
        action=decision.action,
        message_type=decision.message_type,
        reason=decision.reason,
        confidence=confidence,
        evidence_message_ids=";".join(filtered_evidence_ids) if filtered_evidence_ids else "none",
    )


def build_forced_prediction(message_id: str, rule_result: RuleResult) -> Prediction:
    """Builds a Prediction directly from a stage-3 forced RuleResult (R1/R2/R3), skipping
    stage 5 (LLM) entirely per decisions.md ADR-004/ADR-005."""
    evidence_ids = rule_result.evidence_message_ids
    return Prediction(
        message_id=message_id,
        action="mute",
        message_type=rule_result.message_type or "scam",
        reason=rule_result.reason or "Muted by a deterministic safety rule.",
        confidence=config.RULE_FORCED_CONFIDENCE,
        evidence_message_ids=";".join(evidence_ids) if evidence_ids else "none",
    )
