from typing import Dict, List, Set, Tuple


def parse_evidence_ids(raw: str) -> Set[str]:
    raw = (raw or "none").strip()
    if not raw or raw.lower() == "none":
        return set()
    return {x for x in raw.split(";") if x}


def accuracy(predicted: List[str], actual: List[str]) -> float:
    if not predicted:
        return 0.0
    correct = sum(1 for p, a in zip(predicted, actual) if p == a)
    return correct / len(predicted)


def confusion_matrix(predicted: List[str], actual: List[str]) -> Dict[Tuple[str, str], int]:
    """Keys are (actual_label, predicted_label)."""
    matrix: Dict[Tuple[str, str], int] = {}
    for p, a in zip(predicted, actual):
        key = (a, p)
        matrix[key] = matrix.get(key, 0) + 1
    return matrix


def print_confusion_matrix(matrix: Dict[Tuple[str, str], int], labels: List[str], title: str) -> None:
    print(f"\n{title} (rows=actual, cols=predicted)")
    print("".ljust(17) + "".join(label[:10].ljust(11) for label in labels))
    for actual_label in labels:
        row = actual_label[:15].ljust(17)
        for pred_label in labels:
            row += str(matrix.get((actual_label, pred_label), 0)).ljust(11)
        print(row)


def evidence_precision_recall(predicted_raw: str, actual_raw: str) -> Tuple[float, float]:
    pred_set = parse_evidence_ids(predicted_raw)
    actual_set = parse_evidence_ids(actual_raw)
    if not pred_set and not actual_set:
        return 1.0, 1.0
    if not pred_set or not actual_set:
        return 0.0, 0.0
    intersection = pred_set & actual_set
    return len(intersection) / len(pred_set), len(intersection) / len(actual_set)


def confidence_sanity(predictions, actual_actions: List[str]) -> dict:
    correct = [p.confidence for p, a in zip(predictions, actual_actions) if p.action == a]
    incorrect = [p.confidence for p, a in zip(predictions, actual_actions) if p.action != a]
    overconfident_errors = [
        (p.message_id, p.confidence) for p, a in zip(predictions, actual_actions) if p.action != a and p.confidence > 0.85
    ]
    return {
        "mean_confidence_correct": round(sum(correct) / len(correct), 3) if correct else None,
        "mean_confidence_incorrect": round(sum(incorrect) / len(incorrect), 3) if incorrect else None,
        "overconfident_errors": overconfident_errors,
    }
