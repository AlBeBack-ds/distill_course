# ДЗ №2. INT8-квантизация BERT на CPU

[Отчёт](REPORT.md) описывает метод, условия эксперимента и сравнение FP32 с INT8. Исходная модель из ДЗ №1 — `textattack/bert-base-uncased-SST-2`.

- [prepare.py](prepare.py) скачивает зафиксированные версии модели и SST-2, экспортирует BERT в ONNX и квантует линейные слои энкодера.
- [benchmark.py](benchmark.py) считает качество и замеряет задержку и пиковый RSS в отдельных процессах.
- [results/timing.csv](results/timing.csv) содержит сводку задержек. [results/measurements.json](results/measurements.json) хранит окружение, метрики и отдельные замеры. [results/predictions.csv](results/predictions.csv) содержит предсказания на validation.

## Запуск

Выполнить из папки `homework_2` с Python 3.12. На Linux сначала установить CPU-сборку PyTorch. На macOS достаточно установки из `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Команда для Linux:

```bash
python -m pip install 'torch==2.7.1+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
```

Подготовка моделей и запуск:

```bash
python -m pip install -r requirements.txt
python prepare.py
python benchmark.py --threads 2 --warmup 30 --runs 200 --repeats 3 --seed 42
```

Для воспроизведения замера на Linux команду benchmark можно запускать через `taskset -c`, указав по одному логическому CPU на двух разных ядрах. Первый запуск скачивает около 438 MB с Hugging Face и создаёт два файла ONNX. Повторный запуск benchmark использует модели и входы из `.cache/` и обновляет файлы в `results/`.

В репозиторий достаточно загрузить содержимое этой папки без `.cache/`, `.venv/` и `__pycache__/`. После загрузки отправить ссылку на репозиторий через форму курса.
