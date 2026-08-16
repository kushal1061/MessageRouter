from typing import Dict, Tuple

import pandas as pd

import config
from media.asr import extract_audio
from media.ocr import extract_image
from models import MessageRow


def extract(message: MessageRow, tables: Dict[str, pd.DataFrame]) -> Tuple[str, str]:
    """Stage 1 dispatcher. Returns (extracted_text, source) where source is 'ocr' | 'asr' | ''."""
    if message.media_type == "image" and message.media_id:
        images = tables["images"]
        row = images[images["image_id"] == message.media_id]
        if row.empty:
            return "", ""
        file_path = config.DATASET_DIR / row.iloc[0]["file_path"]
        result = extract_image(file_path)
        text = result["extracted_text"] or result["visual_description"]
        return text, "ocr"

    if message.media_type == "voice" and message.media_id:
        voice_notes = tables["voice_notes"]
        row = voice_notes[voice_notes["voice_note_id"] == message.media_id]
        if row.empty:
            return "", ""
        file_path = config.DATASET_DIR / row.iloc[0]["file_path"]
        result = extract_audio(file_path)
        return result["transcript"], "asr"

    return "", ""
