# Deep CV Inference

Домашняя работа по Triton Inference Server. В проекте есть модель для Triton, HTTP/gRPC клиенты, кастомные метрики, запуск Performance Analyzer и подбор конфигурации через Model Analyzer.

## Решение

Модель называется `image_stats` и лежит в формате Triton model repository. Backend выбран `python`, поэтому кастомные метрики добавлены прямо в модель без proxy/BLS.

Вход: батч RGB-изображений `IMAGE` формы `[batch, height, width, 3]`, тип `FP32`, значения в диапазоне `[0, 1]`.

Выходы:

- `FEATURES`: 6 признаков на изображение: средние значения RGB и стандартные отклонения RGB.
- `CLASS_ID`: простой класс по яркости и доминирующему каналу: `0` red-like, `1` green-like, `2` blue-like, `3` dark.

Кастомные метрики:

- `image_stats_processing_time_seconds_total` (`COUNTER`) - суммарное время обработки запросов моделью.
- `image_stats_inflight_requests` (`GAUGE`) - текущее количество запросов внутри `execute`.

В модель добавлен небольшой искусственный delay `IMAGE_STATS_DELAY_MS=5`, чтобы `GAUGE` было видно при scrape `/metrics` под нагрузкой. Его можно отключить:

```bash
docker run --rm --net host -e IMAGE_STATS_DELAY_MS=0 deep-cv-inference:latest
```

## Структура

```text
.
├── Dockerfile
├── Makefile
├── model_repository/
│   └── image_stats/
│       ├── config.pbtxt
│       └── 1/model.py
├── profiling/
│   └── model_analyzer_config.yaml
├── requirements-client.txt
├── reports/
│   └── perf_analyzer/
└── scripts/
    ├── check_metrics.py
    ├── infer_grpc.py
    ├── infer_http.py
    ├── run_model_analyzer.sh
    └── run_perf_analyzer.sh
```

## Запуск сервера

Требования:

- Docker с доступом к NGC образам NVIDIA.
- Для профилирования через SDK контейнер нужен Docker socket.
- На macOS/Apple Silicon используется `--platform linux/amd64`. На Linux x86_64 этот флаг не мешает.

Сборка и запуск:

```bash
make server
```

Эквивалентно:

```bash
docker build --platform linux/amd64 -t deep-cv-inference:latest .
docker run --rm --platform linux/amd64 --name deep-cv-triton -p 8000:8000 -p 8001:8001 -p 8002:8002 deep-cv-inference:latest
```

После старта Triton слушает:

- HTTP: `localhost:8000`
- gRPC: `localhost:8001`
- Metrics: `localhost:8002/metrics`

## Проверка инференса

В отдельном терминале:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-client.txt
```

HTTP:

```bash
python3 scripts/infer_http.py --batch-size 2 --height 224 --width 224
```

gRPC:

```bash
python3 scripts/infer_grpc.py --batch-size 2 --height 224 --width 224
```

Пример HTTP ответа:

```text
FEATURES:
[[0.75       0.5        0.5        0.         0.289805   0.289805  ]
 [0.75       0.5        0.5        0.         0.289805   0.289805  ]]
CLASS_ID:
[[0]
 [0]]
```

Проверка метрик:

```bash
python3 scripts/check_metrics.py
```

Или напрямую через endpoint Triton:

```bash
curl -s localhost:8002/metrics | grep image_stats
```

## Performance Analyzer

Сначала запустите сервер через `make server`.

Профилировщик запускается из SDK контейнера. На macOS Docker Desktop сервер доступен из SDK контейнера через `host.docker.internal:8000`, это уже учтено в `Makefile`.

```bash
make perf
```

Скрипт выполняет:

```bash
perf_analyzer \
  -m image_stats \
  -u localhost:8000 \
  -i http \
  --shape IMAGE:224,224,3 \
  --concurrency-range 1:16:1 \
  --measurement-interval 5000 \
  --percentile 95 \
  -f reports/perf_analyzer/image_stats_perf.csv
```

CSV с результатами сохраняется в `reports/perf_analyzer/image_stats_perf.csv`.

Результаты запуска на MacBook Air через Docker Desktop:

| Concurrency | Throughput, infer/sec | p50 latency, us | p95 latency, us | p99 latency, us | Вывод |
|---:|---:|---:|---:|---:|---|
| 1 | 83.79 | 11971 | 12906 | 13456 | Базовая задержка одного клиента |
| 2 | 92.77 | 21920 | 22239 | 22385 | Throughput вырос, latency примерно удвоилась |
| 4 | 95.54 | 41688 | 44908 | 45509 | Модель близка к насыщению |
| 8 | 95.81 | 83427 | 89102 | 128136 | Throughput почти не растет, очередь увеличивается |
| 16 | 94.87 | 165727 | 178599 | 321309 | Перегрузка: latency сильно выросла без прироста throughput |

Вывод: throughput выходит на плато примерно `95-97 infer/sec` уже при concurrency `3-5`. Дальше пропускная способность почти не растет, зато увеличиваются `Server Queue` и tail latency. Для базовой конфигурации разумный компромисс - concurrency `4-5`: throughput уже близок к максимуму, а p95 latency еще заметно ниже, чем при `8-16`.

## Model Analyzer

Model Analyzer запускается из SDK контейнера и сам стартует Triton в Docker launch mode. У модели нет внешних зависимостей, кроме `numpy` из базового Triton образа, поэтому такой вариант подходит для этого проекта. Если бы модель требовала дополнительные pip-пакеты внутри server image, Model Analyzer пришлось бы ставить в этот же image и запускать оттуда.

Запуск:

```bash
make model-analyzer
```

Перед запуском `make model-analyzer` останавливает контейнер `deep-cv-triton`, потому что Model Analyzer поднимает отдельный Triton и ему нужны свободные порты `8000/8001/8002`.

Конфиг находится в `profiling/model_analyzer_config.yaml`.

Перебираются:

- `max_batch_size`: `1, 4, 8, 16`
- `dynamic_batching.max_queue_delay_microseconds`: `0, 1000, 2000`
- CPU instance count: `1, 2, 4`
- client batch size: `1`
- concurrency: `1, 2, 4, 8, 16`

Результаты сохраняются в:

- `reports/model_analyzer/`
- `artifacts/model_analyzer/`

Запуск завершился успешно: `Profile complete. Profiled 10 configurations for models: ['image_stats']`. Model Analyzer сформировал summary report и detailed reports:

- `reports/model_analyzer/results/metrics-model-inference.csv`
- `reports/model_analyzer/reports/summaries/image_stats/result_summary.pdf`
- `reports/model_analyzer/reports/detailed/image_stats_config_35/detailed_report.pdf`
- `reports/model_analyzer/reports/detailed/image_stats_config_23/detailed_report.pdf`
- `reports/model_analyzer/reports/detailed/image_stats_config_11/detailed_report.pdf`

Лучшие конфигурации по отчету:

| Model config | Max batch size | Queue delay, us | CPU instances | Throughput, infer/sec | p95/p99 latency, ms | Вывод |
|---|---:|---:|---:|---:|---:|---|
| image_stats_config_default | 16 | 1000 | 1 | 96.8 | p99 178.1 | Базовая конфигурация насыщается около 95-98 infer/sec |
| image_stats_config_35 | 16 | 2000 | 4 | 458.5 | p99 90.9 | Лучший throughput при concurrency 16 |
| image_stats_config_23 | 16 | 1000 | 4 | 458.0 | p99 87.4 | Почти тот же throughput, но немного ниже p99 |
| image_stats_config_11 | 16 | 0 | 4 | 441.9 | p99 64.5 | Ниже throughput, зато лучшая tail latency среди топ-3 при concurrency 16 |

Вывод: Model Analyzer нашел конфигурации заметно лучше базовой. Основное улучшение дает увеличение `instance_group.count` с `1` до `4`, потому что Python backend с искусственной задержкой лучше масштабируется несколькими CPU-инстансами. Dynamic batching и queue delay влияют слабее. `config_35` с `2000 us` дал максимальный throughput `458.5 infer/sec`, но `config_23` с `1000 us` почти не уступает по throughput и имеет чуть меньший p99. Если важнее tail latency, лучше выглядит `config_11` без дополнительной задержки очереди.

## Использованные материалы

- Triton Inference Server docs: <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/contents.html>
- Python backend custom metrics: <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/python_backend/README.html#custom-metrics>
- Model Analyzer launch modes: <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/model_analyzer/docs/launch_modes.html>
- Model Analyzer config search: <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/model_analyzer/docs/config_search.html>
