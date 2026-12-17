from common import PREDICTIONS, CONF_MANUAL, CONF_ASR, METRICS, CATEGORIES, read_csv, write_csv
from sklearn.metrics import f1_score, confusion_matrix
import json

# =============================================================
#   metrics.py - задача 5: считаем метрики и матрицы ошибок.
#   Читает predictions.csv (его делает classifier.py) и пишет:
#   metrics.json, confusion_manual.csv, confusion_asr.csv.
# =============================================================
# ======================= ЕГОР ЕРМОЛАЕВ =======================
# =============================================================

def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=CATEGORIES, average="macro", zero_division=0)
# labels - считать по всем 4 классам, даже если какой-то ни разу не угадан
# zero_division=0 - при делении на ноль F1 класса равен 0

def save_confusion(path, y_true, y_pred):
    # строки - истинные классы, столбцы - предсказанные
    matrix = confusion_matrix(y_true, y_pred, labels=CATEGORIES)
    rows = []
    for category, counts in zip(CATEGORIES, matrix):
        row = {"true_category": category}
        for name, number in zip(CATEGORIES, counts):
            row[name] = int(number) # обычное число вместо типа numpy
        rows.append(row)
    write_csv(path, rows, ["true_category"] + CATEGORIES)

def run():
    rows = read_csv(PREDICTIONS)
    y_true = [row["category"] for row in rows]
    y_manual = [row["pred_manual"] for row in rows]
    y_asr = [row["pred_asr"] for row in rows]

    f1_manual = macro_f1(y_true, y_manual)
    f1_asr = macro_f1(y_true, y_asr)
    delta = f1_asr - f1_manual # ASR-ручной

    changed = sum(1 for m, a in zip(y_manual, y_asr) if m != a)
    empty_asr = sum(1 for row in rows if row["transcript_asr"] == "")

    save_confusion(CONF_MANUAL, y_true, y_manual)
    save_confusion(CONF_ASR, y_true, y_asr)

    # названия ключей менять нельзя: их читает report.py
    metrics = {
        "f1_manual": round(f1_manual, 4),
        "f1_asr": round(f1_asr, 4),
        "delta": round(delta, 4),
        "changed": changed,
        "empty_asr": empty_asr,
    }
    with open(METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(metrics)
    return metrics