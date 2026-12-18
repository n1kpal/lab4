#report.py — задача 6: сборка итогового отчёта report.txt

from __future__ import annotations
import json
import platform
from collections import defaultdict
from pathlib import Path
import audit
import classifier
import common
from common import (CATEGORIES, DATASET, PREDICTIONS, METRICS, REPORT, REPORT_NOTES, VOSK_MODEL_NAME, read_csv)
PLACEHOLDER = "Не удалось проанализировать файл"
def load_notes(path: Path | str = REPORT_NOTES) -> dict[str, str]:
    path = Path(path)
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8-sig")
    notes: dict[str, str] = {}
    current_key = None
    current_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current_key is not None:
                notes[current_key.strip()] = "\n".join(current_lines).strip()
            current_key = line[3:].strip()
            current_lines = []
        else:
            if current_key is not None:
                current_lines.append(line)
    if current_key is not None:
        notes[current_key.strip()] = "\n".join(current_lines).strip()
    return notes
def _note(notes: dict[str, str], key: str) -> str:
    value = (notes.get(key) or "").strip()
    return value if value else PLACEHOLDER
def _speaker_table(rows: list[dict[str, str]]) -> str:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "test": 0})
    for row in rows:
        speaker = (row.get("speaker_id") or "").strip()
        split = (row.get("split") or "").strip()
        if speaker and split in ("train", "test"):
            counts[speaker][split] += 1
    speakers = sorted(counts)
    lines = ["диктор  train  test"]
    for s in speakers:
        lines.append(f"{s:<7}{counts[s]['train']:>5}{counts[s]['test']:>6}")
    lines.append(f"Всего: {len(speakers)} диктор(ов)")
    return "\n".join(lines)
def _class_table(rows: list[dict[str, str]]) -> str:
    balance = audit.class_balance(rows)
    lines = ["category  train  test"]
    for cat in CATEGORIES:
        lines.append(
            f"{cat:<10}{balance.get((cat, 'train'), 0):>6}"
            f"{balance.get((cat, 'test'), 0):>6}"
        )
    return "\n".join(lines)
def section_data(notes: dict[str, str] | None = None) -> str:
    notes = notes or {}
    rows = read_csv(DATASET)
    train_n = sum(1 for r in rows if (r.get("split") or "").strip() == "train")
    test_n = sum(1 for r in rows if (r.get("split") or "").strip() == "test")
    errors = audit.audit()
    if errors:
        audit_text = "Найдены ошибки:\n" + "\n".join(f"- {e}" for e in errors)
    else:
        audit_text = "Ошибок нет: формат WAV, полнота, уникальность и разделение train/test в порядке."
    parts = [
        "1. Данные",
        f"Количество WAV: train — {train_n}, test — {test_n}.",
        "",
        "Количество записей по классам:",
        _class_table(rows),
        "",
        "Записи по дикторам:",
        _speaker_table(rows),
        "",
        "Результаты проверок:",
        audit_text,
    ]
    return "\n".join(parts)
def section_method() -> str:
    tfidf = ", ".join(f"{k}={v!r}" for k, v in classifier.TFIDF_PARAMS.items())
    logreg = ", ".join(f"{k}={v!r}" for k, v in classifier.LOGREG_PARAMS.items())
    return "\n".join(
        [
            "2. Метод",
            f"Версия Python: {platform.python_version()}.",
            f"Модель Vosk: {VOSK_MODEL_NAME}.",
            "Нормализация текста: нижний регистр, ё → е, знаки препинания и '_' → пробел, "
            "лишние пробелы убраны; пустой текст остаётся пустым. Одинаково для ручного и ASR-текста.",
            f"TF-IDF: {tfidf}.",
            f"Логистическая регрессия: {logreg}.",
            "TF-IDF и классификатор обучены только на ручных расшифровках train; "
            "на test применяется тот же TF-IDF без повторного обучения.",
        ]
    )
def _matrix_text(path: Path) -> str:
    if not path.exists():
        return f"(файл {path.name} не найден)"
    rows = read_csv(path)
    header = ["true_category"] + CATEGORIES
    lines = [",".join(header)]
    for r in rows:
        lines.append(",".join([r.get("true_category", "")] + [str(r.get(c, "")) for c in CATEGORIES]))
    return "\n".join(lines)
def section_results(metrics: dict, notes: dict[str, str] | None = None) -> str:
    notes = notes or {}
    parts = [
        "3. Результаты на одних и тех же 16 клипах",
        f"Macro-F1 для ручного текста: {metrics.get('f1_manual')}",
        f"Macro-F1 для автоматического текста: {metrics.get('f1_asr')}",
        f"Разница (автоматический минус ручной): {metrics.get('delta')}",
        f"Число записей со сменой категории: {metrics.get('changed')}",
        f"Число пустых автоматических расшифровок: {metrics.get('empty_asr')}",
        "",
        "Матрица ошибок (ручной текст):",
        _matrix_text(common.CONF_MANUAL),
        "",
        "Матрица ошибок (автоматический текст):",
        _matrix_text(common.CONF_ASR),
        "",
        "Пояснение к наиболее частым ошибкам:",
        _note(notes, "ошибки_матриц"),
    ]
    return "\n".join(parts)
def pick_examples(rows: list[dict[str, str]], n: int = 3) -> list[dict[str, str]]:
    changed = []
    errors = []
    rest = []
    for row in rows:
        clip = (row.get("clip_id") or "").strip()
        true_cat = (row.get("category") or "").strip()
        pm = (row.get("pred_manual") or "").strip()
        pa = (row.get("pred_asr") or "").strip()
        if pm != pa:
            changed.append(row)
        elif pm != true_cat or pa != true_cat:
            errors.append(row)
        else:
            rest.append(row)
    key = lambda r: (r.get("clip_id") or "").strip()
    ordered = sorted(changed, key=key) + sorted(errors, key=key) + sorted(rest, key=key)
    return ordered[:n]
def section_examples(rows: list[dict[str, str]], notes: dict[str, str] | None = None) -> str:
    notes = notes or {}
    selected = pick_examples(rows, 3)
    parts = ["4. Разбор трёх клипов"]
    if not selected:
        parts.append("(нет тестовых записей)")
        return "\n".join(parts)
    for i, row in enumerate(selected, start=1):
        clip = (row.get("clip_id") or "").strip()
        true_cat = (row.get("category") or "").strip()
        manual = (row.get("transcript_manual") or "").strip()
        asr = (row.get("transcript_asr") or "").strip()
        pm = (row.get("pred_manual") or "").strip()
        pa = (row.get("pred_asr") or "").strip()
        parts.extend([f"Клип {i}: {clip}", f"Истинный класс: {true_cat}", f"Ручной текст: {manual}", f"Текст Vosk: {asr if asr else '(пусто)'}", f"Предсказание по ручному тексту: {pm}", f"Предсказание по тексту Vosk: {pa}", "Какие слова повлияли:", _note(notes, f"клип {clip}"), "",])
    return "\n".join(parts).rstrip()
def section_conclusion(rows: list[dict[str, str]], notes: dict[str, str] | None = None) -> str:
    notes = notes or {}
    changed = sorted(
        (r.get("clip_id") or "").strip()
        for r in rows
        if (r.get("pred_manual") or "").strip() != (r.get("pred_asr") or "").strip()
    )
    manual_errors = sorted(
        (r.get("clip_id") or "").strip()
        for r in rows
        if (r.get("pred_manual") or "").strip() != (r.get("category") or "").strip()
    )
    dataset_rows = read_csv(DATASET)
    train_speakers = {
        (r.get("speaker_id") or "").strip()
        for r in dataset_rows
        if (r.get("split") or "").strip() == "train"
    }
    test_speakers = {
        (r.get("speaker_id") or "").strip()
        for r in dataset_rows
        if (r.get("split") or "").strip() == "test"
    }
    test_in_train = sorted(test_speakers & train_speakers)
    test_only = sorted(test_speakers - train_speakers)
    def _count_test(speakers: set[str]) -> int:
        return sum(
            1
            for r in dataset_rows
            if (r.get("split") or "").strip() == "test"
            and (r.get("speaker_id") or "").strip() in speakers
        )
    parts = [
        "5. Вывод",
        "Сменили категорию после распознавания: "
        + (", ".join(changed) if changed else "нет"),
        "Ошибки уже на ручном тексте: "
        + (", ".join(manual_errors) if manual_errors else "нет"),
        f"Голоса test, которые были в train: "
        + (", ".join(test_in_train) if test_in_train else "нет")
        + f" ({_count_test(set(test_in_train))} записей test)",
        f"Голоса только в test: "
        + (", ".join(test_only) if test_only else "нет")
        + f" ({_count_test(set(test_only))} записей test)",
        "",
        _note(notes, "вывод"),
    ]
    return "\n".join(parts)
def run() -> None:
    notes = load_notes()
    with open(METRICS, "r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    pred_rows = read_csv(PREDICTIONS)
    header = [
        "ЛР № 4. Голосовая диспетчерская",
        _note(notes, "шапка"),
        "Номер и название варианта: 05 — Техническая поддержка офиса",
        "",
    ]
    body = [
        section_data(notes),
        "",
        section_method(),
        "",
        section_results(metrics, notes),
        "",
        section_examples(pred_rows, notes),
        "",
        section_conclusion(pred_rows, notes),
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(header + body) + "\n", encoding="utf-8")
if __name__ == "__main__":
    run()
