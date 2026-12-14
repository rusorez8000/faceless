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

## Модель AdaFace IR-101

Код рассчитан на ваш экспорт: `input [1,3,112,112] -> output [1,512]`, opset 18,
веса в `adaface.onnx.data` (должен лежать рядом с `adaface.onnx`).
Распознавание IR-101 — 80–90% времени пайплайна, поэтому все рычаги здесь:

```bash
# 1. Проверка модели и скорости на этом сервере
python tools/adaface_tool.py inspect --model adaface.onnx --crops database_crops

# 2. (необязательно) динамический батч: эмбеддинги те же, переиндексация не нужна
python tools/adaface_tool.py make-dynamic --model adaface.onnx --out adaface_dyn.onnx --crops database_crops

# 3. (необязательно) INT8: калибровка на ваших кропах, отчёт о точности и скорости
python tools/adaface_tool.py quantize --model adaface_dyn.onnx --crops database_crops --out adaface_int8.onnx

# 4. Проверка на размеченных людях (labeled/<имя>/*.jpg): AUC, TAR/FAR при
#    порогах вердиктов 0.55/0.40/0.28, рекомендуемые пороги, RGB против BGR
python tools/adaface_tool.py pairs --model adaface.onnx --labeled labeled
```

INT8 — та же сеть: векторы в том же пространстве, что и fp32 (cos того же лица ≈ 0.986).
**Переиндексация существующей fp32-базы и перестройка HNSW не нужны**: новые записи и
запросы считаются в INT8 и ищутся по старой базе (смешанный режим, его проверяет отчёт
`quantize`). Замер на реальных фото с лицами ≥ 28 px (порог пайплайна): потерь в найденных
совпадениях нет, сходство своих ниже на 0.01–0.02. Скорость INT8 на конкретном CPU
показывает тот же отчёт. Калибровка идёт порциями (`--calib-chunk`, ~200 МБ RAM на кроп),
пик ~3 ГБ; калибруйте на ваших реальных кропах (`--calib 1000` и больше).
`FaceEngine.embedding_model_id` — отпечаток весов и предобработки: храните его рядом
с эмбеддингами как метку происхождения. Векторы других весов (например, arcface_r100)
с этой базой несовместимы.

Дополнительно: `FACE_MAX_FACES_PER_IMAGE=N` — эмбеддинги только для N лучших лиц на фото
(толпа из 24 лиц = 5 с CPU), `FACE_RETURN_FEATURE_NORM=1` — добавить в результаты
`feature_norm` (сырая норма признака; у этого экспорта она НЕ отражает качество лица).

## Подбор под сервер

```bash
python bench.py --dir /path/to/typical/photos --configs 8x1,12x1,16x1,4x2 --repeat 2
```

Лучшую конфигурацию задайте через `FACE_WORKERS` / `FACE_INTRA_THREADS`.

## Тесты

```bash
python -m pytest -q tests
```
