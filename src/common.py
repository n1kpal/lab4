"""ЗАГЛУШКА"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "vosk-model-small-ru-0.22"
ASR_RAW = ROOT / "output/asr_raw.csv"
