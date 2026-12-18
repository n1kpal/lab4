"""
audit
задача 2. Проверка датасета
чтение plan.csv, cards.csv, dataset.csv и WAV-файлы,
сбор всех ошибок, возвращение их списка.
"""

import wave
from collections import defaultdict
from pathlib import Path

from common import DATA_DIR, PLAN, CARDS, DATASET, CATEGORIES, read_csv


EXPECTED_CHANNELS = 1
EXPECTED_SAMPWIDTH = 2
EXPECTED_FRAMERATE = 16000
EXPECTED_PER_SPLIT = 4


# Проверка одного WAV

def check_wav(path):
    # Возвращение None, если WAV в порядке, иначе строку с причиной (формулировки — как в П2).
    path = Path(path)

    if not path.exists():
        try:
            rel = path.relative_to(DATA_DIR)
        except ValueError:
            rel = path
        return f"файл не найден: {rel.as_posix()}"

    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            comptype = wf.getcomptype()
    except wave.Error as e:
        return f"не читается как WAV PCM: {e}"
    except EOFError:
        return "файл обрезан"
    except Exception as e:
        return f"не читается как WAV PCM: {e}"

    if comptype != "NONE":
        return f"не читается как WAV PCM: сжатый WAV (comptype={comptype})"

    if channels != EXPECTED_CHANNELS:
        word = "канала" if channels > 1 else "канал"
        return f"{channels} {word}, нужен 1 (моно)"

    if sampwidth != EXPECTED_SAMPWIDTH:
        return f"сэмпл {sampwidth} байта, нужно 2 (16 бит)"

    if framerate != EXPECTED_FRAMERATE:
        return f"частота {framerate} Гц, нужна {EXPECTED_FRAMERATE}"

    if nframes == 0:
        return "нет аудиоданных (0 кадров)"

    return None


# Баланс классов
def class_balance(rows):
    # rows - строки dataset.csv. возвращение dict[(category, split) - count], со всеми парами.
    balance = defaultdict(int)
    for row in rows:
        category = (row.get("category") or "").strip()
        split = (row.get("split") or "").strip()
        if category and split:
            balance[(category, split)] += 1
    for cat in CATEGORIES:
        for split in ("train", "test"):
            balance.setdefault((cat, split), 0)
    return dict(balance)


# Аудит
def audit():
    # Чтение plan.csv, cards.csv, dataset.csv и WAV сам. Возврат списка строк-ошибок.
    errors = []
    plan_rows = read_csv(PLAN)
    cards_rows = read_csv(CARDS)
    dataset_rows = read_csv(DATASET)

    plan_by_clip = {r["clip_id"]: r for r in plan_rows}
    cards_by_card = {r["card_id"]: r for r in cards_rows}

    # Набор clip_id: нет лишних и нет пропавших
    dataset_clips = [(r.get("clip_id") or "").strip() for r in dataset_rows]
    plan_clips = [r["clip_id"] for r in plan_rows]

    dataset_clip_set = set(dataset_clips)
    plan_clip_set = set(plan_clips)
    for clip in sorted(plan_clip_set - dataset_clip_set):
        errors.append(f"dataset.csv: нет записи {clip} из plan.csv")
    for clip in sorted(dataset_clip_set - plan_clip_set):
        errors.append(f"dataset.csv: лишняя запись {clip}, её нет в plan.csv")

    # построчные проверки
    seen_clip = set()
    seen_wav = set()
    card_splits = defaultdict(set)   # card_id -> {split, ...}

    for line_no, row in enumerate(dataset_rows, start=2):
        clip_id = (row.get("clip_id") or "").strip()

        def err(msg, _line=line_no, _clip=clip_id):
            if _line is not None and _clip:
                errors.append(f"строка {_line} ({_clip}): {msg}")
            elif _line is not None:
                errors.append(f"строка {_line}: {msg}")
            else:
                errors.append(msg)

        # Уникальность clip_id и wav_path
        if clip_id:
            if clip_id in seen_clip:
                err("clip_id встречается дважды")
            seen_clip.add(clip_id)

        wav_path = (row.get("wav_path") or "").strip()
        if wav_path:
            if wav_path in seen_wav:
                err(f"wav_path {wav_path} встречается дважды")
            seen_wav.add(wav_path)

        # Совпадение с plan.csv
        plan_row = plan_by_clip.get(clip_id)
        if plan_row is not None:
            for field in ("wav_path", "card_id", "category", "split"):
                got = (row.get(field) or "").strip()
                want = (plan_row.get(field) or "").strip()
                if got != want:
                    err(f"{field} = {got}, а в plan.csv — {want}")

        # category совпадает с cards.csv по card_id
        card_id = (row.get("card_id") or "").strip()
        card_row = cards_by_card.get(card_id)
        if card_row is not None:
            got_cat = (row.get("category") or "").strip()
            want_cat = (card_row.get("category") or "").strip()
            if want_cat and got_cat != want_cat:
                err(f"category = {got_cat}, а в cards.csv — {want_cat}")
            # если в cards.csv вдруг есть split — проверка
            want_split = (card_row.get("split") or "").strip()
            got_split = (row.get("split") or "").strip()
            if want_split and got_split != want_split:
                err(f"split = {got_split}, а в cards.csv — {want_split}")

        # speaker_id и transcript_manual заполнены
        if not (row.get("speaker_id") or "").strip():
            err("пустой speaker_id")
        if not (row.get("transcript_manual") or "").strip():
            err("пустая transcript_manual")

        # WAV существует в правильном формате
        if wav_path:
            wav_err = check_wav(DATA_DIR / wav_path)
            if wav_err is not None:
                err(wav_err)

        # сборка
        if card_id:
            split = (row.get("split") or "").strip()
            if split:
                card_splits[card_id].add(split)

    # Карточка не в train и test одновременно
    for card_id in sorted(card_splits):
        if len(card_splits[card_id]) > 1:
            errors.append(f"карточка {card_id} попала и в train, и в test")

    # по 4 train и 4 test на категорию
    balance = class_balance(dataset_rows)
    for cat in CATEGORIES:
        train_n = balance.get((cat, "train"), 0)
        test_n = balance.get((cat, "test"), 0)
        if train_n != EXPECTED_PER_SPLIT or test_n != EXPECTED_PER_SPLIT:
            errors.append(
                f"категория {cat}: train {train_n}, test {test_n}, "
                f"нужно {EXPECTED_PER_SPLIT} и {EXPECTED_PER_SPLIT}"
            )

    return errors


# Запуск
def _print_balance(balance):
    print("Баланс классов:")
    print(f"{'category':<10}{'train':>6}{'test':>6}")
    for cat in CATEGORIES:
        train_n = balance.get((cat, "train"), 0)
        test_n = balance.get((cat, "test"), 0)
        print(f"{cat:<10}{train_n:>6}{test_n:>6}")


def run():
    """
    баланс и ошибки.
    возвращение True, если ошибок нет, иначе False.
    """
    rows = read_csv(DATASET)
    balance = class_balance(rows)
    _print_balance(balance)
    errors = audit()
    if not errors:
        print("Ошибок нет.")
        return True
    print(f"Найдено ошибок: {len(errors)}")
    for e in errors:
        print(e)
    return False


if __name__ == "__main__":
    run()