from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from config import DATASET_DIR
from models import MessageRow, Prediction

TABLE_FILES = {
    "messages": "messages.csv",
    "users": "users.csv",
    "groups": "groups.csv",
    "group_members": "group_members.csv",
    "business_accounts": "business_accounts.csv",
    "user_business_history": "user_business_history.csv",
    "message_history": "message_history.csv",
    "message_events": "message_events.csv",
    "images": "images.csv",
    "voice_notes": "voice_notes.csv",
    "daily_notification_summary": "daily_notification_summary.csv",
    "sample_messages": "sample_messages.csv",
}


def load_csv(name: str) -> pd.DataFrame:
    """Loads a dataset CSV with every column as string, preserving true empty strings
    (not NaN) so downstream null-pattern checks and string joins behave predictably."""
    path = DATASET_DIR / TABLE_FILES.get(name, name)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_all_tables() -> Dict[str, pd.DataFrame]:
    return {name: load_csv(name) for name in TABLE_FILES if name != "sample_messages"}


def parse_message_row(row) -> MessageRow:
    """Converts a pandas Series (one row of messages.csv/sample_messages.csv/message_history.csv)
    into a validated MessageRow."""
    d = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    return MessageRow(**d)


def write_predictions(predictions: List[Prediction], output_path: Optional[Path] = None) -> None:
    output_path = output_path or (DATASET_DIR / "output.csv")
    df = pd.DataFrame(
        [
            {
                "message_id": p.message_id,
                "action": p.action,
                "message_type": p.message_type,
                "reason": p.reason,
                "confidence": p.confidence,
                "evidence_message_ids": p.evidence_message_ids,
            }
            for p in predictions
        ],
        columns=["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"],
    )
    df.to_csv(output_path, index=False)
