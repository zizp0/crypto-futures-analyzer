"""Проверка библиотек перед запуском анализатора.

Запуск:
    .venv\\Scripts\\python.exe test_libraries.py

Раньше в этом файле была пропущена запятая в списке библиотек, из-за чего
скрипт падал с ошибкой "TypeError: 'tuple' object is not callable".
"""

import importlib
import sys

# (название для человека, имя модуля, что будет, если его нет)
LIBRARIES = [
    ("streamlit", "streamlit", "интерфейс сайта"),
    ("ccxt", "ccxt", "данные с биржи"),
    ("pandas", "pandas", "таблицы и расчёты"),
    ("numpy", "numpy", "математика"),
    ("plotly", "plotly", "график"),
    ("requests", "requests", "запросы к нейросети"),
    ("Pillow", "PIL", "снимки сделок"),
    ("zoneinfo", "zoneinfo", "часовые пояса"),
    ("dotenv", "dotenv", "ключи из файла .env"),
]

OPTIONAL: set[str] = set()


def main() -> int:
    print("Проверяем библиотеки...\n")

    missing_required = []
    for title, module_name, purpose in LIBRARIES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            if module_name in OPTIONAL:
                print(f"[ ПРОПУСК ] {title:12} — {purpose}")
            else:
                print(f"[ ОШИБКА  ] {title:12} — не установлена ({purpose})")
                missing_required.append(title)
            continue
        version = getattr(module, "__version__", "")
        version = f" {version}" if version else ""
        print(f"[   OK    ] {title:12}{version} — {purpose}")

    print()
    if missing_required:
        print("Не хватает библиотек:", ", ".join(missing_required))
        print("Установите их командой:")
        print("    pip install -r requirements.txt")
        return 1

    print("Всё необходимое установлено. Запуск анализатора:")
    print("    двойной клик по файлу START.bat")
    print("    либо в терминале: python -m streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
