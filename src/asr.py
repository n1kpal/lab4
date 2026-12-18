import argparse
import json
import wave

from vosk import Model, KaldiRecognizer, SetLogLevel

from common import (
    DATA_DIR,
    DATASET,
    ASR_RAW,
    DEFAULT_MODEL,
    read_csv,
    write_csv,
)

SetLogLevel(-1)

FIELDNAMES = ["clip_id", "wav_path", "asr_text_raw"]


def _piece(json_str):
    return json.loads(json_str).get("text", "").strip()


def transcribe(model, wav_path):
    parts = []
    with wave.open(str(wav_path), "rb") as wf:
        rec = KaldiRecognizer(model, 16000)

        while True:
            data = wf.readframes(4000)
            if not data:
                break
            if rec.AcceptWaveform(data):
                text = _piece(rec.Result())
                if text:
                    parts.append(text)

        text = _piece(rec.FinalResult())
        if text:
            parts.append(text)

    return " ".join(parts)


def run(model_path=DEFAULT_MODEL):
    rows = [r for r in read_csv(DATASET) if (r.get("split") or "").strip() == "test"]

    model = Model(str(model_path))

    result = []
    for r in rows:
        text = transcribe(model, DATA_DIR / r["wav_path"])
        result.append({
            "clip_id": r["clip_id"],
            "wav_path": r["wav_path"],
            "asr_text_raw": text,
        })
        print(f'{r["clip_id"]}: {text!r}')

    write_csv(ASR_RAW, result, FIELDNAMES)

    empty = [r["clip_id"] for r in result if not r["asr_text_raw"]]
    print(f"Распознано файлов: {len(result)}")
    if empty:
        print(f"Пустых результатов: {len(empty)} ({', '.join(empty)})")
    else:
        print("Пустых результатов: 0")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Распознавание test-записей через Vosk")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="путь к папке модели Vosk")
    args = ap.parse_args()
    run(args.model)
