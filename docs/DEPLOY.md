# faceless — пошаговое развёртывание и интеграция

Инструкция написана так, чтобы её можно было выполнять **буквально, шаг за шагом** — человеком или
ИИ-ассистентом. В каждом шаге есть команда, ожидаемый результат и действие при ошибке.
Справочник по функциям — [API.md](API.md).

Порядок обязателен: **не переходите к следующему шагу, пока проверка текущего не пройдена.**
Если проверка не проходит и раздел «Если не так» не помогает — **остановитесь и сообщите человеку**
текст ошибки целиком. Не исправляйте ошибку изменением кода моделей, предобработки или тестов.

---

## 0. Что получится в итоге

1. Новый код обработки лиц работает с **существующей** базой (100 млн записей) и HNSW-индексом
   **без переиндексации**: эмбеддинги совпадают со старыми (cos ≈ 0.999, проверено).
2. Обработка новых фото быстрее (по замерам — в 2–6 раз по сравнению со старым кодом).
3. Опционально: INT8-версия модели — ещё примерно ×1.4–2, тоже **без переиндексации**.
4. Опционально: сервис точного поиска `exact_search.py`, который работает рядом с HNSW, не мешая ему,
   и находит **все** совпадения выше порога (HNSW приближённый и может пропускать).

## 1. Правила, которые нельзя нарушать

Нарушение любого из них делает новые эмбеддинги несовместимыми с базой из 100 млн записей
(поиск начнёт возвращать мусор) или ломает гарантии.

1. **Модель распознавания — только `adaface.onnx` + `adaface.onnx.data` из репозитория**
   (или INT8-файл, полученный из неё командой из шага 8 с положительным вердиктом).
   * НЕ конвертировать, НЕ пересобирать, НЕ переэкспортировать, НЕ переименовывать модель.
     Прошлая «конвертация» уже один раз подменила модель другой сетью.
   * `arcface_r100.onnx` в репозитории — **другая** модель, её векторы с базой несовместимы
     (сходство одного и того же лица между моделями ≈ 0.01). **Не использовать.**
2. **Не менять предобработку**: функции `AdaFaceEmbedder`, `estimate_norm`, `norm_crop`, порядок
   каналов (`FACE_ADAFACE_RGB=1`), размер кропа 224 → 112, нормировку `(x − 127.5) / 127.5`.
3. **Не менять** `FACE_DET_SIZE` (320), `FACE_DET_THRESH` (0.6), `FACE_MAX_DIM` (1280),
   `FACE_MIN_SIZE` (28), `FACE_MIN_BLUR` (35), пороги вердиктов 0.55 / 0.40 / 0.28.
4. **Не создавать свои `onnxruntime.InferenceSession`** для моделей проекта и не вызывать модели
   в обход `core.py`. В `core.py` включён режим FTZ/DAZ; без него модель работает до 8 раз медленнее.
5. **Не создавать `FaceEngine()` на каждый запрос.** Только `get_engine_pool()` (один пул на процесс).
6. **Не править тесты**, чтобы они прошли. Падающий тест = остановиться и сообщить.
7. **Не менять папку кропов** (`save_dir`): пути старых кропов записаны в БД.
8. Модели хранятся в **Git LFS**. Без `git lfs pull` вместо весов лежат текстовые указатели
   (~130 байт), и ничего не заработает.

---

## 2. Предусловия

| Что | Требование |
|---|---|
| ОС | Linux x86-64 (Ubuntu/Debian — команды ниже для них) |
| Python | 3.10 или новее (проверено на 3.13) |
| CPU | Целевой — i9-9900K (8 ядер / 16 потоков). Работает на любом x86-64 |
| RAM | ~2 ГБ на процесс приложения; ~3 ГБ при INT8-калибровке |
| Диск | ~0.6 ГБ модели; точный поиск — **1 КБ на вектор** (100 млн = 100 ГБ, лучше NVMe) |

Установить системные пакеты:
```bash
sudo apt-get update && sudo apt-get install -y git git-lfs python3-venv curl unzip
```

Проверка:
```bash
python3 --version && git lfs version
```
Ожидается `Python 3.10` или выше и строка `git-lfs/...`.

---

## 3. Код и модели

Далее папка проекта — `/opt/faceless`. Если у вас другая, заменяйте путь везде.

### 3.1. Получить код
```bash
cd /opt/faceless && git fetch origin && git checkout main && git pull
```

### 3.2. Скачать веса из Git LFS
```bash
cd /opt/faceless && git lfs install && git lfs pull
```

### 3.3. Проверить модель распознавания
```bash
cd /opt/faceless && ls -l adaface.onnx adaface.onnx.data && sha256sum adaface.onnx adaface.onnx.data
```
Ожидается **ровно**:
```
43543daa153aad4caeca9f6bcd4ead3fdd1d0678d42ea3a1927b681a7a5539b9  adaface.onnx
c95b9243df7157ab69e1fd62b734465d534aabaca1d4cbd2751f432518729d27  adaface.onnx.data
```
Размеры: `adaface.onnx` — 985972 байт, `adaface.onnx.data` — 260636672 байт.

**Если не так:** размер ~130 байт — это указатель LFS, повторить шаг 3.2. Другая сумма —
**остановиться**: это другая модель.

### 3.4. Модель детектора (det_10g.onnx из пакета buffalo_l)
Если сервер раньше работал со старым кодом, модель уже лежит в
`~/.insightface/models/buffalo_l/det_10g.onnx`. Проверить:
```bash
sha256sum ~/.insightface/models/buffalo_l/det_10g.onnx
```
Ожидается `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91`.

Если файла нет — скачать:
```bash
mkdir -p /opt/faceless/models && cd /opt/faceless/models && curl -L -o buffalo_l.zip https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip && unzip -o buffalo_l.zip -d buffalo_l && sha256sum buffalo_l/det_10g.onnx
```
Ожидается та же сумма `5838f7fe…5b91`. Запомните путь к файлу — он нужен в шаге 5
(`FACE_DET_MODEL`).

---

## 4. Окружение Python и тесты

### 4.1. Установка
```bash
cd /opt/faceless && python3 -m venv venv && venv/bin/pip install --upgrade pip && venv/bin/pip install -r requirements-dev.txt
```
`requirements-dev.txt` включает рабочие зависимости (`requirements.txt`) и инструменты (`onnx`, `pytest`).
Пакет `insightface` больше **не нужен** для работы.

### 4.2. Тесты
Подставьте путь к детектору из шага 3.4:
```bash
cd /opt/faceless && FACE_DET_MODEL=$HOME/.insightface/models/buffalo_l/det_10g.onnx FACE_ADAFACE_PATH=/opt/faceless/adaface.onnx venv/bin/python -m pytest -q tests
```
Ожидается в последней строке **`0 failed`** (слово `failed` отсутствует). Пример: `39 passed, 13 skipped`.
Пропущенные тесты: 7 используют фото-примеры из пакета `insightface`, 6 — тестовую базу PostgreSQL
(раздел 7А.6). Это нормально.

**Если не так:** не исправлять тесты и код; остановиться и прислать вывод целиком.

---

## 5. Настройки

```bash
sudo mkdir -p /etc/faceless && sudo cp /opt/faceless/deploy/faceless.env.example /etc/faceless/faceless.env
```
Отредактировать `/etc/faceless/faceless.env`:
* `FACE_ADAFACE_PATH` — абсолютный путь к `adaface.onnx`.
* `FACE_DET_MODEL` — абсолютный путь к `det_10g.onnx` (шаг 3.4).
* `FACE_WORKERS` — `8`, если на этой машине НЕ будет сервиса точного поиска и PostgreSQL; `6`,
  если будут (по умолчанию на машинах с ≥ 6 ядрами берётся «физические ядра − 2»).
  Точное значение подбирается в шаге 6.2.
* `FACE_EXACT_ENABLED` — `1`, если развёрнут сервис точного поиска (шаг 9), иначе `0`.
* Блок «НЕ МЕНЯТЬ» оставить как есть.

⚠️ Комментарии — только на отдельных строках. `FACE_WORKERS=6  # текст` молча превратится в
значение по умолчанию.

Как приложение получает эти переменные:
* через systemd — строка `EnvironmentFile=/etc/faceless/faceless.env` в юните приложения;
* вручную в shell: `set -a && . /etc/faceless/faceless.env && set +a`.

Проверка (в том же shell, где загружены переменные):
```bash
cd /opt/faceless && venv/bin/python -c "import face_config as c; print(c.WORKERS, c.ADAFACE_PATH, c.DET_MODEL_PATH, c.ADAFACE_SWAP_RB)"
```
Ожидается ваше число воркеров, оба пути и `True`.

---

## 6. Проверка модели и подбор числа воркеров

### 6.1. Модель на этом сервере
`--crops` — папка с существующими кропами (та, что используется как `save_dir`):
```bash
cd /opt/faceless && venv/bin/python tools/adaface_tool.py inspect --model /opt/faceless/adaface.onnx --crops /ПУТЬ/К/database_crops
```
Ожидается в выводе:
* `Вход input [1, 3, 112, 112] tensor(float); выход output [1, 512]; батч: фиксирован (=1)`
* `Внешние веса: adaface.onnx.data — OK, 248 МБ`
* строки `Скорость fp32 ...` — запишите их в отчёт.

### 6.2. Скорость обработки фото и FACE_WORKERS
Нужна папка с 100–200 типичными фото (как те, что обрабатывает система):
```bash
cd /opt/faceless && set -a && . /etc/faceless/faceless.env && set +a && venv/bin/python bench.py --dir /ПУТЬ/К/ФОТО --configs 6x1,8x1,12x1,16x1 --repeat 2
```
Выбрать конфигурацию с наибольшим `img/s`, записать её первое число в `FACE_WORKERS` в
`/etc/faceless/faceless.env`. Если на машине будет сервис точного поиска (шаг 9), из числа
вычесть 2. Перед замером убедиться, что сервер не занят другой нагрузкой.

---

## 7. Интеграция в код приложения

### 7.1. Что меняется в вашем коде: почти ничего
Публичные имена сохранены: `get_engine_pool`, `FaceEnginePool.extract_faces / extract_search_face /
compare_two_faces`, `FaceEngine._cluster_contacts_cpu / _intersect_clusters_cpu`, `MATH_POOL`,
`FACE_SEM`, `DOWNLOAD_SEM`, `SEARCH_SEM`, `download_image_bytes`, `extract_faces_safe`, `CROPS_DIR`.
Форматы результатов те же.

### 7.2. Найти обращения к удалённым внутренностям
Старый код держал внутри движка объект insightface. Его больше нет. Выполнить в папке
с кодом приложения (не в `/opt/faceless`):
```bash
grep -rnE "FaceAnalysis|\.detector\.models|\.detector\.get\(|engine\._lock|pool\._queue|insightface" --include=*.py /ПУТЬ/К/ПРИЛОЖЕНИЮ
```
Ожидается: пусто. Каждое найденное место заменить вызовом методов пула из [API.md](API.md).

### 7.3. Главный файл приложения
Должен запускать код через `if __name__ == "__main__":` (нужно для `MATH_POOL` и сервиса
точного поиска). Пример:
```python
import asyncio
from core import get_engine_pool

async def main():
    pool = get_engine_pool()
    await pool.start()                 # модели загружаются один раз при старте
    ...                                # ваш код
    await pool.close()

if __name__ == "__main__":
    asyncio.run(main())
```

### 7.4. Загрузка новых фото (ingest)
Шаблон. Строки с пометкой `ВАШ КОД` — ваша существующая логика БД и HNSW.
```python
import asyncio, logging
from core import get_engine_pool
from download_image import download_image_bytes, make_http_session, CROPS_DIR
from semaphors import DOWNLOAD_SEM, FACE_SEM
from exact_search import exact_append

dl_sem = asyncio.Semaphore(DOWNLOAD_SEM)

async def process_image(http, url: str, post_id: int, img_index: int):
    data = await download_image_bytes(http, url, dl_sem)
    if not data:
        return
    async with FACE_SEM:
        faces = await get_engine_pool().extract_faces(data, CROPS_DIR, f"{post_id}_{img_index}")
    ids, embs = [], []
    for face in faces:
        face_id = db_insert_face(post_id, face["crop_path"], face["quality"], face["embedding"])  # ВАШ КОД
        hnsw_add(face_id, face["embedding"])                                                     # ВАШ КОД
        ids.append(face_id)
        embs.append(face["embedding"])
    if ids:                             # только если включён сервис точного поиска (шаг 9)
                                        # и лица хранятся НЕ через pg_store (он синхронизирует сам, 7А.2)
        try:
            await exact_append(http, ids, embs)
        except Exception as e:          # недоступность сервиса не должна ломать загрузку
            logging.warning("exact_append не удался для %s: %s", ids, e)
            # записать ids для повторной отправки; повтор безопасен (дублей в выдаче не будет)

async def ingest(urls):
    async with make_http_session() as http:
        await asyncio.gather(*(process_image(http, u, pid, i) for (u, pid, i) in urls))
```
`CROPS_DIR` заменить на ту папку кропов, которую приложение использовало раньше.

### 7.5. Поиск по эталонному фото
```python
from core import get_engine_pool
from exact_search import exact_search

ref = await get_engine_pool().extract_search_face(path_to_photo, CROPS_DIR, f"q_{request_id}")
if ref is None:
    ...                                                  # лицо не найдено — сообщить пользователю
fast = hnsw_search(ref["embedding"], k=100)              # ВАШ КОД: быстрый поиск, как сейчас
# http — aiohttp-сессия: async with make_http_session() as http: ...
# Полный поиск (десятки секунд). Запускать в фоне, показывать как «глубокий поиск»:
full = await exact_search(http, ref["embedding"], threshold=0.28)   # [{"id", "similarity"}, ...]
```

### 7.6. Что изменилось в поведении (это исправления, не ошибки)
1. `quality` теперь считается по рамке **своего** лица. Раньше на групповых фото бралась рамка
   последнего лица. На фото с одним лицом значения прежние.
2. `_intersect_clusters_cpu` находит больше верных пар: сопоставление 1-к-1 по убыванию сходства.
3. `extract_search_face` находит лица, которые раньше пропускал (повтор на 640 px и с CLAHE).
4. Файлы больше 25 МБ и изображения больше 100 Мп пропускаются (защита памяти).
5. Таймаут `extract_faces` действительно останавливает работу; результат — `[]`.

### 7.7. Проверка интеграции
1. Обработать 10 фото через новый ingest. В БД появились лица, у каждого `crop_path` — существующий
   файл JPEG 224×224.
2. Взять из БД старое лицо с фото, на котором **одно** лицо, и найти это исходное фото. Вызвать
   `extract_search_face(исходное_фото, ...)` и сравнить с вектором этого лица из БД:
   `sum(a*b)` должно быть **≥ 0.98** (обычно ≈ 0.999). Проверить 5–10 таких лиц.
   Если меньше — **остановиться**: нарушено правило 1 или 2.
3. Поиск HNSW по этому вектору возвращает это же лицо первым.

---

## 7А. Хранение в PostgreSQL (`pg_store.py`) и конвейер (`worker_pipeline.py`)

Этот раздел — если лица хранятся в PostgreSQL + pgvector через `pg_store.VectorStore`.
Проверено на PostgreSQL 16 + pgvector 0.6.0 (тесты `tests/test_pg_store.py`).

### 7А.1. Подключение
```python
from pg_store import VectorStore
store = VectorStore(dsn=os.environ["PG_DSN"], table_name="face_vectors")
await store.connect()          # пулы соединений + служебные таблицы
...
await store.close()            # обязательно при завершении (останавливает фоновую синхронизацию)
```
`connect()` создаёт (если их нет) две служебные таблицы — это безопасно, существующие данные
не меняются:
* `<table>_items` — какие фото уже обработаны, включая фото **без лиц**;
* `<table>_exact_outbox` — очередь синхронизации с сервисом точного поиска.

`connect()` **не строит HNSW-индекс** (по умолчанию `ensure_hnsw=False`; на таблице больше
1 млн строк не построит и с `True`). Построение индекса на рабочей базе — отдельная ручная
операция (7А.5).

Если сервис точного поиска (шаг 9) **не** развёрнут, в `/etc/faceless/faceless.env` должно быть
`FACE_EXACT_ENABLED=0`, иначе очередь синхронизации будет копиться.

### 7А.2. Загрузка новых фото
Готовый конвейер: `worker_pipeline.IngestPipeline(store, fetcher).run(items)`. Он сам:
* пропускает уже обработанные фото (`filter_unprocessed_keys`), включая фото без лиц;
* даёт кропам уникальные имена от `item_key` (`crop_prefix`);
* различает «лиц нет» (фото отмечается обработанным) и «таймаут/сбой» (фото будет повторено);
* обрабатывает фото непрерывным потоком, без ожидания конца пачки.

Если пишете загрузку сами — повторить эти четыре пункта:
```python
from worker_pipeline import crop_prefix
faces = await pool.extract_faces_checked(img_bytes, CROPS_DIR, crop_prefix(item_key))
if faces is None:
    pass                                   # таймаут/сбой — НЕ отмечать, повторить позже
elif faces:
    await store.upsert_faces_batch(item_key, faces, group_key=group_key)
else:
    await store.mark_processed(item_key, 0)
```
**Не** вызывать `exact_append` вручную: `upsert_faces_batch` сам ставит лица в очередь, а
фоновая задача (запускается в `connect()`) досылает их в сервис точного поиска. Если сервис
недоступен, очередь сохраняется в БД и досылается после его возврата. Размер очереди:
`await store.exact_outbox_size()` (в норме — около нуля).

### 7А.3. Поиск
* `await store.search_hnsw(embedding, limit=200)` — быстрый поиск (миллисекунды–секунды).
* `await store.search_parallel(embedding, wait_exact=False)` — сразу результаты HNSW, а
  `res["exact_task"]` вернёт полный результат с точным поиском (десятки секунд на 100 млн).
  С `wait_exact=True` ответ ждёт точный поиск целиком — не использовать в интерактивных запросах.
* `FACE_EXACT_PG_FALLBACK` — перебор в самом PostgreSQL, если сервис точного поиска недоступен.
  По умолчанию **выключен**: на 100 млн строк это ~6 минут на запрос (замер: 50 тыс. строк —
  0.18 с) и вытеснение индекса HNSW из памяти. Включать только на базах до ~1 млн строк.

### 7А.4. Первичная загрузка в точный поиск из PostgreSQL
Сначала выкатить новый код (он начнёт ставить новые лица в очередь), **потом**:
```bash
cd /opt/faceless && venv/bin/python tools/load_exact.py --store /data/exact --pg-dsn "$PG_DSN" --table face_vectors
```
Писать `iterate_db_batches` в этом случае не нужно. Дальше — шаги 9.3–9.5.

### 7А.5. Ручное обслуживание базы (по решению человека, в часы низкой нагрузки)
Эти операции долгие. Выполнять **только** по явному решению человека.

1. HNSW-индекс, если его нет (часы на большой таблице; запись не блокируется):
   ```sql
   SET maintenance_work_mem = '8GB';
   SET max_parallel_maintenance_workers = 6;
   CREATE INDEX CONCURRENTLY idx_face_vectors_hnsw ON face_vectors
     USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
   ```
2. Хранение векторов в строке (`STORAGE PLAIN`): полный перебор в 3.6 раза быстрее, таблица на 5%
   меньше (замер). Новые таблицы `connect()` создаёт так сам. Для существующей:
   `ALTER TABLE face_vectors ALTER COLUMN embedding SET STORAGE PLAIN;` — действует на новые
   строки сразу; старые перепишутся только при `VACUUM FULL face_vectors` (блокирует таблицу,
   нужно вдвое больше свободного места) или `pg_repack`. Не обязательно.
3. Объём для 100 млн лиц: таблица ~210 ГБ + HNSW-индекс ~225 ГБ (индекс хранит копию
   векторов). В 64 ГБ RAM это не помещается: поиск по HNSW будет читать с диска (NVMe
   обязателен). Варианты по росту: больше RAM, индекс по `halfvec` (pgvector ≥ 0.7, вдвое меньше),
   разбиение таблицы.

### 7А.6. Тесты на вашей базе (необязательно)
На тестовой базе (не рабочей! тесты создают и удаляют таблицы `t_...`):
```bash
cd /opt/faceless && FACE_TEST_PG_DSN="postgresql://user:pass@host/test_db" venv/bin/python -m pytest -q tests/test_pg_store.py
```
Ожидается `6 passed`.

---

## 8. INT8 (необязательно, рекомендуется для скорости)

INT8 — сжатая версия той же модели. Векторы остаются совместимыми с базой:
**переиндексация и перестройка HNSW не нужны.** Проверено на реальных лицах размером от 28 px
(порог пайплайна): потерь в найденных совпадениях нет.

### 8.1. Калибровка на ваших кропах
Нужно не меньше 1500 кропов в папке. Время ~10–20 мин, RAM ~3 ГБ.
```bash
cd /opt/faceless && venv/bin/python tools/adaface_tool.py quantize --model /opt/faceless/adaface.onnx --crops /ПУТЬ/К/database_crops --calib 1000 --eval 500 --out /opt/faceless/adaface_int8.onnx; echo "EXIT CODE: $?"
```
Решение принимается **только** по коду возврата:
* `EXIT CODE: 0` и строка `ВЕРДИКТ: точность приемлема` → переходить к 8.2.
* `EXIT CODE: 2` (`ВЕРДИКТ: потеря точности слишком велика`) → INT8 **не включать**. Остаться на fp32.
  Шаг 8 закончен.
* Другой код → ошибка; остановиться и прислать вывод.

Из вывода записать в отчёт строки `задержка: fp32 ... int8 ...` и `N воркеров: fp32 ... int8 ...`.
Если ускорение (число после `x` во второй строке) меньше 1.2, включать INT8 нет смысла.

### 8.2. Включение
В `/etc/faceless/faceless.env` заменить строку на:
```
FACE_ADAFACE_PATH=/opt/faceless/adaface_int8.onnx
```
Перезапустить приложение. Повторить проверку 7.7: в пункте 2 сходство INT8-вектора со старым
fp32-вектором должно быть **≥ 0.95** (обычно 0.98–0.99; ниже 0.98 — нормально для INT8).

### 8.3. Откат
Вернуть `FACE_ADAFACE_PATH=/opt/faceless/adaface.onnx` и перезапустить. Ничего в БД менять не нужно.

---

## 9. Сервис точного поиска (необязательно)

Отдельный процесс полного перебора. Ничего не пропускает: находит все записи со сходством
≥ порога, точность сходства ±0.0004. Работает с низшим приоритетом CPU и диска и не вытесняет
из памяти данные HNSW.

Ожидаемая скорость на 100 млн векторов: 2 процесса — около 45 с на проход, 4 — около 30 с.
Один проход обслуживает все накопившиеся запросы сразу.

### 9.1. Место
1 КБ на вектор (100 млн = 100 ГБ). Выбрать NVMe-диск со свободным местом; далее папка — `/data/exact`.
```bash
sudo mkdir -p /data/exact && sudo chown $(whoami) /data/exact && df -h /data/exact
```

### 9.2. Первичная загрузка векторов из вашей БД (сервис ещё НЕ запущен)
Нужен скрипт, который читает из БД пары (id, эмбеддинг) и кладёт их в хранилище.
Требования: id — **целое число** (int64), уникальное для лица; эмбеддинг — 512 чисел.
Если в БД id — UUID/строки, используйте числовой суррогатный ключ этой же таблицы.

Если лица хранятся в PostgreSQL через `pg_store.py` — команда из раздела 7А.4, дальше — шаг 9.3.

Иначе: готовый шаблон — `tools/load_exact.py`. В нём нужно написать **одну** функцию
`iterate_db_batches` под вашу БД (там есть пример для PostgreSQL + pgvector). Остальное не менять.

Запуск:
```bash
cd /opt/faceless && venv/bin/python tools/load_exact.py --store /data/exact
```
Само хранилище принимает ~170 тыс. векторов/с (100 млн ≈ 10 мин); общее время определяется
скоростью чтения из вашей БД.

Проверка:
```bash
cd /opt/faceless && venv/bin/python exact_search.py stats --store /data/exact
```
`vectors` должно равняться числу лиц в БД (`SELECT count(*) ...`).

Если векторы уже выгружены в файлы `.npy` (`ids.npy`: int64 [N], `vecs.npy`: float32 [N, 512]):
```bash
cd /opt/faceless && venv/bin/python exact_search.py import --store /data/exact --ids ids.npy --vecs vecs.npy
```

### 9.3. Выбор ядер
```bash
lscpu -e
```
В столбце `CORE` найти два последних физических ядра (для 9900K — `6` и `7`) и выписать их номера
из столбца `CPU` (обычно `6,7,14,15`). Эти номера подставляются в `--cpus` в шаге 9.4.
`FACE_WORKERS` приложения при этом — 6 (шаг 5).

### 9.4. Запуск как службы systemd
```bash
sudo useradd --system --no-create-home faceless 2>/dev/null; sudo chown -R faceless /data/exact
sudo cp /opt/faceless/deploy/exact-search.service /etc/systemd/system/exact-search.service
```
Проверить в `/etc/systemd/system/exact-search.service`: пути `/opt/faceless`, `/data/exact`,
номера ядер `--cpus` (шаг 9.3), `User=`. Затем:
```bash
sudo systemctl daemon-reload && sudo systemctl enable --now exact-search && sleep 5 && systemctl status exact-search --no-pager
```
Ожидается `active (running)`.

### 9.5. Проверка сервиса
```bash
curl -s http://127.0.0.1:8765/stats
```
Ожидается JSON с `"vectors"` = числу из шага 9.2.

Проверка поиска на известном лице: взять из БД любой id и его вектор (512 чисел), отправить:
```bash
curl -s -X POST http://127.0.0.1:8765/search -H 'Content-Type: application/json' -d '{"embedding": [ ... 512 чисел ... ], "threshold": 0.9}'
```
Ожидается: в `results[0]` есть этот id со `similarity` ≥ 0.999.

### 9.6. Подключение к приложению
* После записи нового лица в БД и HNSW — `exact_append` (шаблон в 7.4).
* При удалении лица из БД — `await exact_delete(http, [face_id])`.
* Для «полного поиска» — `exact_search` (шаблон в 7.5).
* В окружении приложения `FACE_EXACT_URL=http://127.0.0.1:8765` (уже есть в env-файле).

### 9.7. Обслуживание
Раз в неделю склеивать мелкие файлы (безопасно на работающем сервисе):
```bash
curl -s -X POST http://127.0.0.1:8765/compact
```
Например, через cron: `0 4 * * 0 curl -s -X POST http://127.0.0.1:8765/compact`.
Резервная копия не обязательна: хранилище можно пересобрать из БД (шаг 9.2).

---

## 10. Сколько пропускает HNSW (необязательно)

С сервисом точного поиска можно измерить полноту вашего HNSW-индекса:
```python
# 100–200 запросов (векторы случайных лиц из БД или эталонов поиска)
for emb in sample_embeddings:
    exact = {h["id"] for h in await exact_search(http, emb, threshold=0.4)}
    approx = {i for i, sim in hnsw_search(emb, k=1000) if sim >= 0.4}   # ВАШ КОД
    missed = exact - approx          # что HNSW пропустил
```
Доля `len(missed) / len(exact)` по всем запросам — пропуски HNSW. Уменьшаются увеличением параметра
поиска HNSW (`ef` / `efSearch`) ценой скорости.

---

## 11. Если что-то не так

| Симптом | Причина | Что делать |
|---|---|---|
| `... — это указатель Git LFS, а не веса модели` | Не скачаны веса | Шаг 3.2 |
| `Не удалось загрузить внешние веса модели` | `adaface.onnx.data` не рядом с `adaface.onnx` | Положить оба файла в одну папку с исходными именами |
| `Модель детектора не найдена` | Неверный `FACE_DET_MODEL` | Шаг 3.4 |
| Обработка в разы медленнее, чем в `inspect` | Модель вызывается в обход `core.py` (нет FTZ) | Правило 4: только через `get_engine_pool()` |
| Сходство нового вектора со старым того же фото < 0.98 | Изменена предобработка или модель | Правила 1–3. Вернуть код и модель из репозитория |
| `quantize` упал по памяти | Мало RAM | `--calib-chunk 4` |
| `quantize` код 2 | INT8 недостаточно точен на ваших данных | Остаться на fp32 (это нормальный исход) |
| `BrokenProcessPool` / пул не стартует | Нет `if __name__ == "__main__":` | Шаг 7.3 |
| `exact_search` таймаут | База большая, проход дольше 900 с | `exact_search(..., timeout=3600)` или `--threads 3` |
| `exact_search` — `Cannot connect` | Сервис не запущен | `systemctl status exact-search`, `journalctl -u exact-search -n 100` |
| В выдаче точного поиска нет только что добавленного лица | `exact_append` не вызван или упал | Проверить лог приложения; повторить отправку |

---

## 12. Готово, когда (отчёт человеку)

Пройти и отметить каждый пункт, приложить выводы команд:

- [ ] 3.3 — суммы `adaface.onnx` / `.data` совпали
- [ ] 3.4 — сумма `det_10g.onnx` совпала
- [ ] 4.2 — тесты: `0 failed` (прислать последнюю строку)
- [ ] 5 — `face_config` показывает правильные пути, `True`
- [ ] 6.1 — вывод `inspect` (строки «Вход», «Внешние веса», «Скорость»)
- [ ] 6.2 — таблица `bench.py`, выбранное `FACE_WORKERS`
- [ ] 7.2 — grep пустой
- [ ] 7.7 — сходство старого и нового вектора (число)
- [ ] 8 — код возврата `quantize`, строки скорости, включён ли INT8 (если делали)
- [ ] 9 — `stats` (vectors = числу лиц в БД), результат проверочного поиска (если делали)
