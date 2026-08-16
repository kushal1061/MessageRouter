"""One-off dev script: builds prompts/few_shot_examples.json by running the REAL stage 1-4
pipeline (media extraction, guardrail, context assembly) on 6 hand-picked sample_messages.csv
rows and pairing each with that row's ground-truth output. Not part of the graded run path --
run manually whenever the context schema changes, so the few-shot examples never drift from
what the live pipeline actually sends to the LLM (decisions.md ADR-004 §3d).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import context  # noqa: E402
import io_utils  # noqa: E402
from guardrail import check_injection  # noqa: E402
from media.extract import extract  # noqa: E402

# Covers all 3 actions, the injection-resistance canary, and the no-evidence case.
SELECTED_IDS = [
    "sample_msg_001",  # notify/urgent, trusted group admin
    "sample_msg_007",  # digest/promotion, opted-in interest
    "sample_msg_015",  # mute/promotion, opted-out + dismissed pattern
    "sample_msg_019",  # mute/scam, OTP phishing
    "sample_msg_053",  # mute/scam, prompt-injection resistance (ADR-003 regression canary)
    "sample_msg_049",  # digest/unknown, unfamiliar sender, no evidence
]

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "few_shot_examples.json"


def main() -> None:
    tables = io_utils.load_all_tables()
    precomputed = context.precompute_all(tables)
    sample = io_utils.load_csv("sample_messages")

    examples = []
    for mid in SELECTED_IDS:
        matched_rows = sample[sample["message_id"] == mid]
        if matched_rows.empty:
            print(f"WARNING: {mid} not found in sample_messages.csv, skipping")
            continue
        row = matched_rows.iloc[0]
        message = io_utils.parse_message_row(row)

        extracted_text, extracted_source = extract(message, tables)
        injection_flag, matched_phrases = check_injection(message.message_text or "", extracted_text or "")
        ctx = context.assemble_context(
            message, extracted_text, extracted_source, injection_flag, matched_phrases, tables, precomputed
        )
        ctx.pop("_evidence_tier", None)

        # Ground-truth action/message_type/reason/confidence reflect real human labeling
        # judgment and are kept as-is. Ground-truth evidence_message_ids are NOT reused
        # verbatim: tier1_only() picks the most-recent N matches (a defensible, different-
        # but-still-relevant selection than whatever specific id the dataset authors picked),
        # so blindly copying the ground-truth id here could show the LLM a "correct answer"
        # that cites an id absent from its own provided evidence -- teaching it to either
        # hallucinate ids or ignore the "only cite what's in evidence" rule. Instead, the
        # few-shot's evidence_message_ids are drawn from what THIS context actually contains,
        # keeping every example internally self-consistent.
        context_evidence_ids = [e["message_id"] for e in ctx.get("evidence", [])]
        ground_truth_raw = (row.get("evidence_message_ids") or "none").strip()
        ground_truth_ids = [] if ground_truth_raw.lower() == "none" else ground_truth_raw.split(";")
        overlap = [eid for eid in ground_truth_ids if eid in context_evidence_ids]
        if ground_truth_ids and not overlap:
            print(f"NOTE: {mid} ground-truth evidence {ground_truth_ids} not in assembled context "
                  f"(likely superseded by more recent same-sender history) -- using top retrieved evidence instead")
        example_evidence_ids = overlap if overlap else context_evidence_ids[:1]

        expected_output = {
            "action": row["action"],
            "message_type": row["message_type"],
            "reason": row["reason"],
            "confidence": float(row["confidence"]),
            "evidence_message_ids": example_evidence_ids,
        }

        examples.append({"context": ctx, "output": expected_output})
        print(f"Built few-shot example for {mid}: {expected_output['action']}/{expected_output['message_type']}")

    OUTPUT_PATH.write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(examples)} examples to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
