"""Runs the REAL pipeline (pipeline.process_message) over all 30 rows of
dataset/sample_messages.csv and scores predictions against each row's ground-truth columns.
Independent of dataset/messages.csv / dataset/output.csv (disjoint id namespaces). Run:

    python code/evaluation/main.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config  # noqa: E402
import context  # noqa: E402
import io_utils  # noqa: E402
import pipeline  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    accuracy,
    confidence_sanity,
    confusion_matrix,
    evidence_precision_recall,
    parse_evidence_ids,
    print_confusion_matrix,
)

CANARY_IDS = ["sample_msg_052", "sample_msg_053"]  # decisions.md ADR-003 injection-resistance canaries


def main() -> None:
    tables = io_utils.load_all_tables()
    precomputed = context.precompute_all(tables)
    sample = io_utils.load_csv("sample_messages")

    predictions = []
    for _, row in sample.iterrows():
        message = io_utils.parse_message_row(row)
        predictions.append(pipeline.process_message(message, tables, precomputed))

    actual_actions = sample["action"].tolist()
    actual_types = sample["message_type"].tolist()
    actual_evidence = sample["evidence_message_ids"].tolist()
    actual_reasons = sample["reason"].tolist()
    message_id_to_pos = {mid: i for i, mid in enumerate(sample["message_id"])}

    predicted_actions = [p.action for p in predictions]
    predicted_types = [p.message_type for p in predictions]

    print("=" * 72)
    print("CANARY CHECK (decisions.md ADR-003 injection-resistance regression test)")
    print("=" * 72)
    canary_pass = True
    for mid in CANARY_IDS:
        pos = message_id_to_pos.get(mid)
        if pos is None:
            print(f"  {mid}: NOT FOUND in sample_messages.csv")
            canary_pass = False
            continue
        pred = predictions[pos]
        ok = pred.action == "mute"
        canary_pass = canary_pass and ok
        print(f"  {mid}: predicted={pred.action:8s} {'PASS' if ok else '*** FAIL ***'}")
    print(f"\n>>> CANARY: {'PASS' if canary_pass else 'FAIL'} <<<\n")

    print("=" * 72)
    print("ACCURACY")
    print("=" * 72)
    action_acc = accuracy(predicted_actions, actual_actions)
    type_acc = accuracy(predicted_types, actual_types)
    n_action_correct = sum(p == a for p, a in zip(predicted_actions, actual_actions))
    n_type_correct = sum(p == a for p, a in zip(predicted_types, actual_types))
    print(f"  action accuracy:       {action_acc:.1%}  ({n_action_correct}/{len(actual_actions)})")
    print(f"  message_type accuracy: {type_acc:.1%}  ({n_type_correct}/{len(actual_types)})")

    print_confusion_matrix(confusion_matrix(predicted_actions, actual_actions), list(config.ACTIONS), "ACTION confusion matrix")
    print_confusion_matrix(
        confusion_matrix(predicted_types, actual_types), list(config.MESSAGE_TYPES), "MESSAGE_TYPE confusion matrix"
    )

    print("\n" + "=" * 72)
    print("EVIDENCE OVERLAP")
    print("=" * 72)
    precisions, recalls, exact_matches = [], [], 0
    for pred, actual_raw in zip(predictions, actual_evidence):
        p, r = evidence_precision_recall(pred.evidence_message_ids, actual_raw)
        precisions.append(p)
        recalls.append(r)
        if parse_evidence_ids(pred.evidence_message_ids) == parse_evidence_ids(actual_raw):
            exact_matches += 1
    print(f"  mean precision:  {sum(precisions) / len(precisions):.1%}")
    print(f"  mean recall:     {sum(recalls) / len(recalls):.1%}")
    print(f"  exact-set match: {exact_matches}/{len(predictions)} ({exact_matches / len(predictions):.1%})")

    print("\n" + "=" * 72)
    print("CONFIDENCE SANITY")
    print("=" * 72)
    sanity = confidence_sanity(predictions, actual_actions)
    print(f"  mean confidence when action correct:   {sanity['mean_confidence_correct']}")
    print(f"  mean confidence when action incorrect: {sanity['mean_confidence_incorrect']}")
    if sanity["overconfident_errors"]:
        print("  overconfident errors (confidence>0.85 but wrong action):")
        for mid, conf in sanity["overconfident_errors"]:
            print(f"    {mid}: confidence={conf}")
    else:
        print("  no overconfident errors")

    print("\n" + "=" * 72)
    print("REASON TEXT for mismatches (manual review -- not auto-scored, see code/evaluation/main.py docstring)")
    print("=" * 72)
    any_mismatch = False
    for pred, a_action, a_type, a_reason in zip(predictions, actual_actions, actual_types, actual_reasons):
        if pred.action != a_action or pred.message_type != a_type:
            any_mismatch = True
            print(f"  {pred.message_id}:")
            print(f"    predicted: {pred.action}/{pred.message_type} -- {pred.reason}")
            print(f"    actual:    {a_action}/{a_type} -- {a_reason}")
    if not any_mismatch:
        print("  no mismatches")

    report_df = pd.DataFrame(
        [
            {
                "message_id": p.message_id,
                "predicted_action": p.action,
                "actual_action": aa,
                "predicted_type": p.message_type,
                "actual_type": at,
                "predicted_confidence": p.confidence,
                "actual_confidence": ac,
                "predicted_evidence": p.evidence_message_ids,
                "actual_evidence": ae,
                "predicted_reason": p.reason,
                "actual_reason": ar,
            }
            for p, aa, at, ac, ae, ar in zip(
                predictions, actual_actions, actual_types, sample["confidence"], actual_evidence, actual_reasons
            )
        ]
    )
    report_path = Path(__file__).resolve().parent / "eval_report.csv"
    report_df.to_csv(report_path, index=False)
    print(f"\nWrote detailed per-row report to {report_path}")


if __name__ == "__main__":
    main()
