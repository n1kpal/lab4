import common
from common import PREDICTIONS, normalize, read_csv, write_csv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# =============================================================
#   classifier.py - задача 4: обучение и два прогона модели.
#   Читает dataset.csv и asr_raw.csv, пишет predictions.csv.
# =============================================================

DATASET = getattr(common, "DATASET", "dataset.csv")
ASR_RAW = getattr(common, "ASR_RAW", "asr_raw.csv")
RANDOM_STATE = getattr(common, "RANDOM_STATE", 42)

TFIDF_PARAMS = {
    "analyzer": "char_wb",
    "ngram_range": (2, 4),
    "sublinear_tf": True,
}

LOGREG_PARAMS = {
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
}

PREDICTION_COLUMNS = [
    "clip_id",
    "category",
    "transcript_manual",
    "transcript_asr",
    "pred_manual",
    "pred_asr",
]


def _extract_manual_text(row: dict) -> str:
    """Достаёт ручную расшифровку из строки dataset.csv независимо от точного имени колонки."""
    for key in ("transcript_manual", "transcript", "text", "manual_text", "manual"):
        if key in row:
            return row[key]
    raise KeyError(
        f"В dataset.csv не найдена колонка с ручной расшифровкой. Ключи строки: {list(row.keys())}"
    )


def load_data():
    """
    Читает dataset.csv и asr_raw.csv.
    Отдаёт:
      - train_texts: список сырых (не нормализованных) train-текстов
      - train_labels: список train-меток
      - test_records: список словарей с ключами clip_id, category, manual, asr
    """
    dataset_rows = read_csv(DATASET)
    asr_rows = read_csv(ASR_RAW)

    asr_by_id = {
        row["clip_id"].strip(): row.get("asr_text_raw", "")
        for row in asr_rows
    }

    train_texts = []
    train_labels = []
    test_records = []

    for row in dataset_rows:
        split = row["split"].strip()
        clip_id = row["clip_id"].strip()
        category = row["category"].strip()
        manual_raw = _extract_manual_text(row)

        if split == "train":
            train_texts.append(manual_raw)
            train_labels.append(category)
        elif split == "test":
            if clip_id not in asr_by_id:
                raise KeyError(
                    f"Для тестового clip_id='{clip_id}' нет строки в {ASR_RAW}. "
                    "Сначала запустите asr.py (задача 3)."
                )
            test_records.append(
                {
                    "clip_id": clip_id,
                    "category": category,
                    "manual": manual_raw,
                    "asr": asr_by_id[clip_id],
                }
            )

    return train_texts, train_labels, test_records


def train(texts, labels):
    """Обучает TF-IDF векторизатор и логистическую регрессию строго на train."""
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = vectorizer.fit_transform(texts)

    model = LogisticRegression(**LOGREG_PARAMS)
    model.fit(X_train, labels)

    return vectorizer, model

def predict(vectorizer, model, texts):
    """Преобразует тексты и возвращает список предсказанных категорий той же длины."""
    X = vectorizer.transform(texts)
    return [str(label) for label in model.predict(X)]


def run():
    raw_train_texts, train_labels, test_records = load_data()

    norm_train_texts = [normalize(text) for text in raw_train_texts]
    norm_test_manual = [normalize(rec["manual"]) for rec in test_records]
    norm_test_asr = [normalize(rec["asr"]) for rec in test_records]

    vectorizer, model = train(norm_train_texts, train_labels)

    preds_manual = predict(vectorizer, model, norm_test_manual)
    preds_asr = predict(vectorizer, model, norm_test_asr)

    output_rows = []
    for rec, t_man, t_asr, p_man, p_asr in zip(
        test_records, norm_test_manual, norm_test_asr, preds_manual, preds_asr
    ):
        output_rows.append(
            {
                "clip_id": rec["clip_id"],
                "category": rec["category"],
                "transcript_manual": t_man,
                "transcript_asr": t_asr,
                "pred_manual": p_man,
                "pred_asr": p_asr,
            }
        )

    write_csv(PREDICTIONS, output_rows, PREDICTION_COLUMNS)

if __name__ == "__main__":
    run()