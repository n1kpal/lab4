"""Точка входа проекта, запускает конвеер."""

from argparse import ArgumentParser
from pathlib import Path
import sys

# Добавляем src в sys.path
src = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(src))

import asr
import audit
import classifier
import common
import metrics
import report

def main():
    parser = ArgumentParser()
    parser.add_argument("--model", default=str(common.DEFAULT_MODEL), help="Путь к папке с моделью Vosk")
    parser.add_argument("--skip-asr", action="store_true", help="Если указана то пропускает распознавание (для случаев когда распознавание уже было проведено)")
    args = parser.parse_args()

    print("1) Аудит")
    if not audit.run():
        print("Ошибка")
        return 1

    if args.skip_asr:
        if not common.ASR_RAW.exists():
            print(f"{common.ASR_RAW.name} не найден — запустите без --skip-asr.")
            return 2
        print("2) Распознавание пропущено")
    else:
        print("2) Распознавание")
        asr.run(args.model)

    print("3) Классификатор")
    classifier.run()

    print("4) Метрики")
    result = metrics.run()
    print(f"    macro-F1 ручной {result['f1_manual']}, ASR {result['f1_asr']}")

    print("5) Отчёт")
    report.run()

    print("Готово")

    return 0

if __name__ == "__main__":
    sys.exit(main())
