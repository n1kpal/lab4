"""Общие константы, пути и вспомогательные функции проекта ЛР №4."""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"

PLAN = DATA_DIR / "plan.csv"
CARDS = DATA_DIR / "cards.csv"
DATASET = DATA_DIR / "dataset.csv"
AUDIO_DIR = DATA_DIR / "audio"

VOSK_MODEL_NAME = "vosk-model-small-ru-0.22"
DEFAULT_MODEL = DATA_DIR / "models" / VOSK_MODEL_NAME
TEMPLATES_DIR = DATA_DIR / "templates"

ASR_RAW = OUTPUT_DIR / "asr_raw.csv"
PREDICTIONS = OUTPUT_DIR / "predictions.csv"
CONF_MANUAL = OUTPUT_DIR / "confusion_manual.csv"
CONF_ASR = OUTPUT_DIR / "confusion_asr.csv"
METRICS = OUTPUT_DIR / "metrics.json"
REPORT = OUTPUT_DIR / "report.txt"
REPORT_NOTES = DATA_DIR / "report_notes.txt"

CATEGORIES = ["account", "network", "printer", "software"]
PRED_FIELDS = [
    "clip_id",
    "category",
    "transcript_manual",
    "transcript_asr",
    "pred_manual",
    "pred_asr",
]
RANDOM_STATE = 42


def read_csv(path: Path | str) -> list[dict[str, str]]:
    """Читает CSV в utf-8-sig и возвращает список словарей со строковыми значениями."""
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=",", restval="")
        rows: list[dict[str, str]] = []
        for row in reader:
            cleaned = {
                k: (v if v is not None else "")
                for k, v in row.items()
                if k is not None
            }
            rows.append(cleaned)
        return rows


def write_csv(
    path: Path | str,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    """Записывает список словарей в CSV в кодировке utf-8-sig с разделителем-запятой."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter=",")
        writer.writeheader()
        writer.writerows(rows)


def normalize(text: str | None) -> str:
    """Нормализует текст: нижний регистр, ё->е, знаки препинания и '_' -> пробел."""
    if not text:
        return ""
    lowered = text.lower().replace("ё", "е")
    return re.sub(r"[\W_]+", " ", lowered).strip()
