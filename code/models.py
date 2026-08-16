from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from config import MESSAGE_TYPES


class MessageRow(BaseModel):
    message_id: str
    user_id: str
    conversation_type: Literal["personal", "group", "business"]
    group_id: Optional[str] = None
    business_id: Optional[str] = None
    sender_user_id: Optional[str] = None
    created_at: str
    message_text: str = ""
    media_type: Optional[str] = None
    media_id: Optional[str] = None
    forwarded_count: int = 0

    @field_validator("group_id", "business_id", "sender_user_id", "media_type", "media_id", mode="before")
    @classmethod
    def blank_to_none(cls, v):
        if v is None:
            return None
        v = str(v).strip()
        return v if v else None

    @field_validator("forwarded_count", mode="before")
    @classmethod
    def coerce_int(cls, v):
        if v is None or v == "":
            return 0
        return int(v)


class EvidenceOutcome(BaseModel):
    opened: bool = False
    replied: bool = False
    dismissed: bool = False
    muted_after_message: bool = False
    reported: bool = False


class EvidenceItem(BaseModel):
    message_id: str
    match_tier: Literal["metadata", "semantic"]
    similarity: Optional[float] = None
    created_at: str
    message_text_snippet: str
    outcome: EvidenceOutcome


class RuleResult(BaseModel):
    """Output of stage 3 (rules.py). forced=True means stage 5 (LLM) is skipped.

    evidence_message_ids is populated via context.tier1_only() even when forced=True
    (decisions.md ADR-005: forced mutes still get cheap metadata-only evidence)."""

    forced: bool = False
    rule_id: Optional[str] = None  # "R1" | "R2" | "R3"
    message_type: Optional[str] = None
    reason: Optional[str] = None
    injection_flag: bool = False
    injection_matched_phrases: List[str] = Field(default_factory=list)
    evidence_message_ids: List[str] = Field(default_factory=list)


class LLMDecision(BaseModel):
    """Validated output of stage 5 (llm_decision.py), before stage-6 confidence calibration."""

    action: Literal["notify", "digest", "mute"]
    message_type: str
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_message_ids: List[str] = Field(default_factory=list)

    @field_validator("message_type")
    @classmethod
    def check_message_type(cls, v):
        if v not in MESSAGE_TYPES:
            raise ValueError(f"invalid message_type: {v!r}, must be one of {MESSAGE_TYPES}")
        return v


class Prediction(BaseModel):
    """One row of the final dataset/output.csv."""

    message_id: str
    action: Literal["notify", "digest", "mute"]
    message_type: str
    reason: str
    confidence: float
    evidence_message_ids: str  # "none" or "id1;id2;..."
