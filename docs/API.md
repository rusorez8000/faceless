# faceless — справочник API

Точные сигнатуры, форматы результатов и поведение при ошибках. Всё ниже сверено с кодом.
Пошаговое развёртывание — в [DEPLOY.md](DEPLOY.md).

## Модули

| Файл | Что внутри |
|---|---|
| `core.py` | Детекция (SCRFD) + распознавание (AdaFace IR-101), пул воркеров, кропы |
| `face_config.py` | Все настройки (переменные окружения `FACE_*`), определение ядер CPU |
| `face_math.py` | Кластеризация лиц и пересечение кластеров (только numpy) |
| `semaphors.py` | Общие семафоры и пул процессов `MATH_POOL` |
| `download_image.py` | Скачивание картинок (aiohttp) с лимитом размера |
| `exact_search.py` | Точный поиск полным перебором (сервис + клиент) |
| `pg_store.py` | Хранение и поиск в PostgreSQL + pgvector, очередь синхронизации с точным поиском |
| `worker_pipeline.py` | Потоковый конвейер загрузки новых фото |
| `bench_pipeline.py` | Замер всего конвейера (загрузка + поиск под нагрузкой) |
| `bench.py` | Замер скорости обработки, подбор `FACE_WORKERS` |
| `tools/adaface_tool.py` | Проверка модели, INT8, динамический батч, проверка на размеченных лицах |

## Эмбеддинг: что это и как сравнивать

* `embedding` — `list[float]` длины **512**, L2-нормирован (длина вектора = 1.0).
* Сходство двух лиц = скалярное произведение (= косинус): `sum(a[i] * b[i])`, от −1 до 1.
* В векторной БД/HNSW метрика — **inner product** или **cosine** (для единичных векторов одно и то же).
  НЕ L2 без нормировки.
* Пороги проекта (в `compare_two_faces`): `≥ 0.55` — high, `≥ 0.40` — medium, `≥ 0.28` — low,
  ниже — разные люди. `FACE_MATCH_THRESHOLD = 0.4`.

## core.py

### `get_engine_pool() -> FaceEnginePool`
Единственный пул на процесс (синглтон). **Всегда** получать пул только так.

### `await pool.start()`
Загружает модели (~1–2 с). Необязательно: иначе загрузятся при первом вызове.

### `await pool.extract_faces(img_bytes, save_dir, prefix, timeout=30.0) -> list[dict]`
Все лица на фото. Для массовой загрузки новых фото.

* `img_bytes` — байты файла (JPEG/PNG/WebP/BMP). GIF, HTML и мусор → `[]`.
* `save_dir` — корень папки кропов. **Использовать ту же папку, что и раньше**: пути кропов
  уже записаны в БД.
* `prefix` — уникальная строка для имени файла кропа (например `"{post_id}_{img_index}"`).
* Возвращает список (может быть пустым), каждый элемент:
  ```python
  {
      "embedding": [512 float],   # L2-нормирован
      "quality": float,           # площадь_рамки * уверенность_детектора * min(резкость, 350)
      "crop_path": str,           # save_dir/ab/cd/{prefix}_face_{i}.jpg, кроп 224x224 JPEG q95
      # "feature_norm": float     # только если FACE_RETURN_FEATURE_NORM=1 (НЕ оценка качества)
  }
  ```
* Фильтры: рамка лица < 28 px или размытое лицо (дисперсия Лапласиана < 35) — пропускаются.
* Ошибки и таймаут **не бросают исключение**: возвращается `[]`, ошибка пишется в лог.
* Таймаут считается с момента начала обработки (ожидание в очереди не считается).

### `await pool.extract_faces_checked(img_bytes, save_dir, prefix, timeout=30.0) -> list | None`
Как `extract_faces`, но различает исходы: `list` (в т.ч. `[]` — лиц нет или файл не изображение) или
`None` — таймаут/сбой, фото **не** проанализировано (повторить позже, не отмечать обработанным).

### `await pool.extract_search_face(image_path, save_dir, prefix, timeout=30.0) -> dict | None`
Самое крупное лицо на фото-эталоне (для поиска).

* `image_path` — путь к файлу на диске.
* Возвращает `{"embedding": [512 float], "crop_path": str}` или `None` (лицо не найдено / ошибка).
* Если на 320 px лицо не найдено, автоматически пробует улучшение контраста (CLAHE) и 640 px.
* Получает следующий свободный воркер вне очереди (раньше массовой обработки), но массовую
  обработку на остальных воркерах не останавливает.

### `await pool.compare_two_faces(image_path_1, image_path_2, save_dir, prefix, timeout=30.0) -> dict`
Сравнение двух фото 1-на-1.
```python
# успех
{"status": "success", "face1": {...}, "face2": {...}, "raw_cosine": float,
 "cosine_distance": float, "similarity_percent": float,
 "verdict": str, "level": "high" | "medium" | "low" | "none"}
# лицо не найдено
{"status": "error", "face1": dict | None, "face2": dict | None, "error": str}
```

### `await pool.close()`
Корректное завершение (дожидается текущих задач).

### `FaceEngine` (синхронное использование)
`FaceEngine()` загружает модели; объект потокобезопасен. Методы:
`get_faces_from_bytes(img_bytes, save_dir, prefix)`, `extract_search_face(image_path, save_dir, prefix)` —
те же результаты, что у пула. Создавать **один раз** на процесс, не на каждый запрос.

`FaceEngine.embedding_model_id` — строка-отпечаток модели (16 hex). Для `adaface.onnx` из репозитория
(fp32) это `d0d2274bcf0f1a4c`. У INT8-версии id другой.

### Кластеризация (через пул процессов)
```python
import asyncio
from core import FaceEngine, MATH_POOL
loop = asyncio.get_running_loop()
clusters = await loop.run_in_executor(MATH_POOL, FaceEngine._cluster_contacts_cpu, companions, 0.29)
mutual = await loop.run_in_executor(MATH_POOL, FaceEngine._intersect_clusters_cpu, clusters_a, clusters_b, 0.29)
```
* `companions` — список dict с ключом `"embedding"` (+ любые свои поля, например `"id"`, `"page_url"`).
* `_cluster_contacts_cpu` → список кластеров (списков копий dict), первый элемент кластера — лидер;
  `"embedding"` в копиях нормирован. Исходные dict не меняются. Векторы с NaN/нулевые — отбрасываются.
* `_intersect_clusters_cpu` → `[{"contact_faces", "cluster_a", "cluster_b", "similarity"}]`,
  сопоставление 1-к-1 по убыванию сходства.
* Главный файл приложения должен иметь `if __name__ == "__main__":` (иначе пул процессов не запустится).

## download_image.py
* `make_http_session(**kwargs) -> aiohttp.ClientSession` — сессия с пулом соединений и кэшем DNS.
* `await download_image_bytes(session, url, sem, max_bytes=None) -> bytes | None` —
  `None` при любой ошибке, статусе ≠ 200 или размере > `FACE_MAX_DOWNLOAD_BYTES` (25 МБ).
* `await extract_faces_safe(engine, img_bytes, save_dir, prefix, timeout=30.0)` — то же, что
  `pool.extract_faces` (аргумент `engine` игнорируется, оставлен для совместимости).
* `CROPS_DIR` — папка кропов по умолчанию (`<папка проекта>/database_crops`).

## semaphors.py
`FACE_SEM` (asyncio.Semaphore, `FACE_WORKERS * 2`), `DOWNLOAD_SEM` (int, 45), `SEARCH_SEM` (1),
`MATH_POOL` (общий ProcessPoolExecutor). Импорт `semaphors` включает uvloop, если он установлен.

## exact_search.py (точный поиск)

Отдельный сервис. Сравнивает запрос со **всеми** векторами, поэтому ничего не пропускает
(в отличие от HNSW). Сходства в ответе точны до ±0.0004.

### Клиент (из основного приложения)
```python
from exact_search import exact_search, exact_append, exact_delete
await exact_append(session, ids, embeddings)            # ids: list[int], embeddings: list[list[512]]
await exact_delete(session, ids)
hits = await exact_search(session, embedding, threshold=0.28, top_k=None, timeout=900)
# hits: [{"id": int, "similarity": float}, ...] по убыванию сходства
```
* `session` — `aiohttp.ClientSession`. URL сервиса — `FACE_EXACT_URL` (по умолчанию `http://127.0.0.1:8765`).
* `threshold` — вернуть **все** записи со сходством ≥ порога. `top_k` — k лучших. Можно оба.
  Нельзя оба `None`.
* id — **целые числа** (int64), id из вашей БД. Один id = одно лицо. id не переиспользовать
  после удаления.
* Повторная отправка того же id (после сбоя) безопасна: в выдаче он будет один раз.
* Поиск идёт **десятки секунд** на 100 млн записей. Вызывать в фоне, не в обработчике,
  который ждёт пользователь с коротким таймаутом.
* Исключения: при недоступном сервисе — `aiohttp.ClientError`; при ошибке сервиса — `aiohttp.ClientResponseError`.

### HTTP API сервиса
| Метод | Тело запроса | Ответ |
|---|---|---|
| `POST /search` | `{"embedding": [512] }` или `{"embeddings": [[512], ...]}`, `"threshold": 0.28`, `"top_k": null` | `{"results": [[{"id", "similarity"}, ...]], "stats": {...}, "precision": "±0.0004"}` |
| `POST /append` | `{"ids": [int], "embeddings": [[512], ...]}` | `{"appended": n}` |
| `POST /delete` | `{"ids": [int]}` | `{"deleted": n}` |
| `POST /flush` | — | `{"flushed": n}` — сбросить буфер новых векторов на диск |
| `POST /compact` | — | `{"merged_segments": n}` — склеить мелкие файлы (между проходами) |
| `GET /stats` | — | `{"vectors", "segments", "dtype", "queued", "last_scan"}` |

### CLI
```
python exact_search.py import  --store DIR --ids ids.npy --vecs vecs.npy [--batch 1000000]
python exact_search.py serve   --store DIR [--host 127.0.0.1] [--port 8765] [--threads 2] [--cpus 6,7,14,15]
python exact_search.py stats   --store DIR
python exact_search.py compact --store DIR        # только при ОСТАНОВЛЕННОМ сервисе
```

## pg_store.py (PostgreSQL + pgvector)

```python
store = VectorStore(dsn=None, *, table_name="face_vectors", exact_url=None, exact_enabled=None)
await store.connect(ensure_schema=True, ensure_hnsw=False, exact_sync=True)
await store.close()
```
* `connect` — пулы `pool` (запись) и `search_pool` (поиск); служебные таблицы `<table>_items`,
  `<table>_exact_outbox`; при `FACE_EXACT_ENABLED=1` запускает фоновую досылку очереди.
  HNSW строит только при `ensure_hnsw=True` и таблице < 1 млн строк.
* `await store.filter_unprocessed_keys(keys) -> list[str]` — какие фото ещё не обработаны
  (учитывает и фото без лиц, и старые строки без записи в `_items`).
* `await store.upsert_faces_batch(item_key, faces, group_key=None, match_threshold=0.4) -> list[int]` —
  лица одного фото одной транзакцией. Похожее лицо того же фото (косинусное расстояние < 0.4)
  заменяется версией с большим `quality`, кроп проигравшей удаляется. Возвращает id вставленных
  и обновлённых лиц. Отмечает фото обработанным, ставит лица в очередь точного поиска.
* `await store.mark_processed(item_key, faces=0)` — отметить фото без лиц.
* `await store.search_hnsw(embedding, limit=200, max_distance=0.59) -> list[dict]` — поля
  `id, item_key, group_key, crop_path, quality_score, created_at, similarity`.
* `await store.search_parallel(embedding, limit=200, exact_threshold=0.41, exact_timeout=900, wait_exact=True)` →
  `{"results", "hnsw_count", "exact_count", "exact_only_count", "exact_backend", "exact_error",
  "hnsw_error", "exact_pending"}`; при `wait_exact=False` — сразу результаты HNSW и
  `"exact_task"` (asyncio.Task с полным результатом).
* `await store.search_exact(...)`, `search_exact_pg(...)` — только точный поиск (сервис / перебор в PostgreSQL).
* `await store.cluster_cooccurrences(...)`, `find_mutual_clusters(...)` — кластеры совместных появлений.
* `await store.cleanup_near_duplicates(days=1, threshold=0.35) -> int` — порциями, под теми же блокировками, что и запись.
* `await store.exact_sync_once() -> int`, `store.start_exact_sync()`, `await store.exact_outbox_size() -> int` —
  очередь синхронизации с точным поиском.
* Партиции: `VectorStore(..., partition_rows=None)` (по умолчанию `FACE_PG_PARTITION_ROWS`; для
  НОВОЙ таблицы — RANGE по id), `await store.ensure_partitions(spare=2) -> int` (создать заранее;
  вызывается сам при старте и каждые 5 минут), `await store.leaf_partitions() -> list[dict]`
  (`name`, `rows`, `has_hnsw`). `search_parallel` добавляет `hnsw_partitions` (сколько опрошено) и
  `hnsw_partitions_skipped` (партиции без готового индекса).
* `InMemoryVectorStore()` — тот же API в памяти (бенчмарки и тесты без PostgreSQL).

## tools/pg_partitions.py
`status` — партиции и индексы; `build-indexes --memory 16GB --workers 6` — построить недостающие
HNSW по одной партиции (продолжает с места остановки; код 0 — всё готово, 2 — нет);
`create-next --rows N` — создать следующие партиции (только схема pg_store).

## worker_pipeline.py

* `PhotoItem(item_key, source_ref, group_key=None)`.
* Источники: `LocalDirFetcher` (диск), `HttpFetcher` (URL), `SyntheticFetcher` (шум, для нагрузки).
* `IngestPipeline(store, fetcher, *, pool=None, save_dir="database_crops", face_sem=None, batch_size=64,
  infer_timeout=30.0, skip_existing=True, concurrency=None)`; `await pipeline.run(items) -> PipelineMetrics`
  (`.summary()` — словарь со скоростью и временем этапов; `retry_later` — фото с таймаутом/сбоем).
* `crop_prefix(item_key) -> str` — уникальный стабильный префикс имени кропа.

## Переменные окружения

| Переменная | По умолчанию | Смысл | Можно менять? |
|---|---|---|---|
| `FACE_ADAFACE_PATH` | `adaface.onnx` рядом с core.py | Модель распознавания | Только на `adaface.onnx` или проверенный INT8 из неё |
| `FACE_DET_MODEL` | `~/.insightface/models/buffalo_l/det_10g.onnx` | Модель детектора | Только путь |
| `FACE_WORKERS` | физ. ядра − 2 (при ≥ 6 ядрах), иначе физ. ядра | Параллельных воркеров | Да (подбор через bench.py) |
| `FACE_INTRA_THREADS` | 1 | Потоков ONNX Runtime на воркер | Да, но 1 — лучшее |
| `FACE_EXACT_URL` | `http://127.0.0.1:8765` | Адрес сервиса точного поиска | Да |
| `FACE_EXACT_ENABLED` | 1 | pg_store использует сервис точного поиска (очередь + поиск) | Да: 0, если сервис не развёрнут |
| `FACE_EXACT_PG_FALLBACK` | 0 | Перебор в PostgreSQL при недоступном сервисе | Только на базах до ~1 млн строк |
| `FACE_HNSW_EF_SEARCH` | 250 | Полнота/скорость HNSW (поднимается до `limit` автоматически) | Да |
| `PG_DSN` | — | Строка подключения к PostgreSQL | Да |
| `FACE_PG_PARTITION_ROWS` | 0 | Строк в партиции для НОВОЙ таблицы (рекомендуется 5000000) | Только до создания таблицы |
| `FACE_PG_FANOUT` | 1 | Поиск по партициям параллельно (1) или одним запросом (0) | Да (1 быстрее в 2–3.5 раза) |
| `FACE_PG_FANOUT_CONCURRENCY` | = `FACE_DB_SEARCH_POOL_MAX` | Параллельных запросов к партициям | Да |
| `FACE_PG_LEGACY_PROCESSED_CHECK` | 1 | Проверять «обработано» и по таблице лиц | 0 после заполнения `_items` (7А.5) |
| `FACE_DB_POOL_MIN` / `FACE_DB_POOL_MAX` | 8 / 36 | Пул соединений записи | Да (учитывать `max_connections` сервера) |
| `FACE_DB_SEARCH_POOL_MIN` / `FACE_DB_SEARCH_POOL_MAX` | 2 / 6 | Пул соединений поиска | Да |
| `FACE_MAX_FACES_PER_IMAGE` | 0 (без лимита) | Лимит лиц на фото | Да |
| `FACE_MAX_DOWNLOAD_BYTES` | 26214400 (25 МБ) | Лимит размера скачивания | Да |
| `FACE_DOWNLOAD_CONCURRENCY` | 45 | `DOWNLOAD_SEM` | Да |
| `FACE_RETURN_FEATURE_NORM` | 0 | Добавлять `feature_norm` в результат | Да (это НЕ оценка качества) |
| `FACE_ADAFACE_RGB` | 1 | Порядок каналов для модели | **НЕТ** — ломает совместимость с базой |
| `FACE_DET_SIZE` | 320 | Размер входа детектора | **НЕТ** |
| `FACE_DET_THRESH` | 0.6 | Порог детектора | **НЕТ** |
| `FACE_MAX_DIM` | 1280 | Длинная сторона фото после декодирования | **НЕТ** |
| `FACE_ORT_PROVIDERS` | `CPUExecutionProvider` | Бэкенд ONNX Runtime | Только `CUDAExecutionProvider` для разовой переиндексации на GPU |
