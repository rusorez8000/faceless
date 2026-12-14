# faceless — извлечение и сравнение лиц на CPU

SCRFD (детекция) + AdaFace (эмбеддинги) через ONNX Runtime, asyncio-пул воркеров.
Настроено под многоядерный x86 без GPU (по умолчанию — Intel Core i9-9900K, 8C/16T, AVX2).

## Установка

```bash
pip install -r requirements.txt
```

Модели: `adaface.onnx` — рядом с `core.py` (или `FACE_ADAFACE_PATH`);
детектор `det_10g.onnx` из `buffalo_l` — в `~/.insightface/models/buffalo_l/`
(скачивается автоматически, если установлен `insightface`, или задаётся через `FACE_DET_MODEL`).

## Использование

```python
from core import get_engine_pool

pool = get_engine_pool()
await pool.start()                                   # необязательно: иначе ленивая инициализация
faces = await pool.extract_faces(img_bytes, "database_crops", "post123")
ref = await pool.extract_search_face("query.jpg", "database_crops", "q1")
cmp = await pool.compare_two_faces("a.jpg", "b.jpg", "database_crops", "cmp1")
await pool.close()
```

Синхронно: `FaceEngine().get_faces_from_bytes(...)` — объект потокобезопасен.
Кластеризация: `FaceEngine._cluster_contacts_cpu` / `_intersect_clusters_cpu`
(или `face_math.*`) — можно отправлять в `MATH_POOL`.

## Настройки (переменные окружения)

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `FACE_WORKERS` | число физических ядер (8) | параллельных воркеров инференса |
| `FACE_INTRA_THREADS` | 1 | потоков ORT на воркер |
| `FACE_DET_SIZE` | 320 | вход детектора для массовой обработки |
| `FACE_DET_SIZE_FALLBACK` | 640 | повтор для эталона поиска, если на 320 лицо не найдено |
| `FACE_MAX_DIM` | 1280 | длинная сторона фото после декодирования |
| `FACE_MAX_PIXELS` | 100 000 000 | отсечение «pixel bomb» |
| `FACE_MAX_DOWNLOAD_BYTES` | 25 МБ | максимальный размер скачиваемого файла |
| `FACE_ADAFACE_RGB` | 1 | порядок каналов для AdaFace (см. ниже) |
| `FACE_ADAFACE_MAX_BATCH` | 16 | размер батча AdaFace |
| `FACE_DOWNLOAD_CONCURRENCY` | 45 | `DOWNLOAD_SEM` |
| `FACE_MATH_WORKERS` | 2 | процессов в `MATH_POOL` |

`FACE_ADAFACE_RGB`: оригинальный AdaFace обучен на BGR, а код всегда подавал RGB.
Не меняйте без полной переиндексации базы — старые и новые эмбеддинги станут несовместимы.

## Подбор под сервер

```bash
python bench.py --dir /path/to/typical/photos --configs 8x1,12x1,16x1,4x2 --repeat 2
```

Лучшую конфигурацию задайте через `FACE_WORKERS` / `FACE_INTRA_THREADS`.

## Тесты

```bash
python -m pytest -q tests
```
