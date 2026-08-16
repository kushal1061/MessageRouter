"""Entry point: reads dataset/messages.csv, routes every message through the six-stage
pipeline (pipeline.py), and writes dataset/output.csv. Run from anywhere:

    python code/main.py

Requires GEMINI_API_KEY and GROQ_API_KEY in code/.env (see code/.env.example)."""

import logging
import sys

try:
    from tqdm import tqdm
except ImportError:  # tqdm is a convenience-only dependency
    def tqdm(iterable, **kwargs):
        return iterable

import context
import io_utils
import pipeline
from models import Prediction
from runtime_logging import setup_logging


def main() -> None:
    log_path = setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Starting router run. Live log: %s", log_path)

    tables = io_utils.load_all_tables()
    logger.info("Loaded dataset tables. messages=%s", len(tables["messages"]))
    precomputed = context.precompute_all(tables)
    messages_df = tables["messages"]
    logger.info("Precomputation complete. Beginning per-message routing.")

    predictions = []
    failures = []
    fallback_count = 0

    for index, (_, row) in enumerate(
        tqdm(list(messages_df.iterrows()), desc="Routing messages", total=len(messages_df)),
        start=1,
    ):
        message_id = row["message_id"]
        try:
            logger.info("Message %s/%s: processing %s", index, len(messages_df), message_id)
            message = io_utils.parse_message_row(row)
            prediction = pipeline.process_message(message, tables, precomputed)
        except Exception as exc:  # noqa: BLE001 - one bad row must never abort the whole run
            failures.append((message_id, str(exc)))
            logger.exception("Message %s failed with an unexpected exception", message_id)
            prediction = Prediction(
                message_id=message_id,
                action="digest",
                message_type="unknown",
                reason="Automated fallback: an unexpected error occurred while processing this message.",
                confidence=0.30,
                evidence_message_ids="none",
            )
        predictions.append(prediction)
        if prediction.reason.startswith("Automated fallback:"):
            fallback_count += 1
            logger.warning("Message %s used fallback output", message_id)
        else:
            logger.info(
                "Message %s completed: action=%s type=%s confidence=%s evidence=%s",
                message_id,
                prediction.action,
                prediction.message_type,
                prediction.confidence,
                prediction.evidence_message_ids,
            )

    io_utils.write_predictions(predictions)
    logger.info(
        "Run finished. Wrote %s predictions to dataset/output.csv. fallback_rows=%s unexpected_failures=%s",
        len(predictions),
        fallback_count,
        len(failures),
    )

    print(f"\nWrote {len(predictions)} predictions to dataset/output.csv")
    print(f"Live run log: {log_path}")
    if failures:
        print(f"\n{len(failures)} message(s) hit an unexpected error and used the safe fallback:", file=sys.stderr)
        for message_id, error in failures:
            print(f"  {message_id}: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
