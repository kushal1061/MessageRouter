from typing import Any, Dict

import context
import llm_decision
import rules
import validation
from media.extract import extract
from models import MessageRow, Prediction


def process_message(message: MessageRow, tables: Dict[str, Any], precomputed: Dict[str, Any]) -> Prediction:
    """Orchestrates stages 1-6 for ONE message row. Shared by main.py and evaluation/main.py
    so both the real submission run and the scoring run exercise identical logic."""
    # Stage 1: media extraction (OCR/ASR)
    extracted_text, extracted_source = extract(message, tables)

    # Stages 2+3: injection pre-check + deterministic rules (rules.py calls guardrail
    # internally so the injection check only ever runs once per message)
    rule_result = rules.evaluate_rules(message, extracted_text, tables)
    if rule_result.forced:
        return validation.build_forced_prediction(message.message_id, rule_result)

    # Stage 4: context assembly + evidence retrieval
    ctx = context.assemble_context(
        message,
        extracted_text,
        extracted_source,
        rule_result.injection_flag,
        rule_result.injection_matched_phrases,
        tables,
        precomputed,
    )
    evidence_tier = ctx.pop("_evidence_tier", "none")

    # Stage 5: LLM decision
    raw_output = llm_decision.decide(ctx)

    # Stage 6: validation + confidence calibration
    return validation.validate_and_build_prediction(message.message_id, raw_output, ctx.get("evidence", []), evidence_tier)
