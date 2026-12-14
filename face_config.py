#face_config.py
"""
Единая конфигурация и определение железа.

Модуль лёгкий (только stdlib), его можно импортировать откуда угодно, в том
числе из дочерних процессов, без загрузки OpenCV / ONNX Runtime.

Все параметры переопределяются переменными окружения (FACE_*), значения по
умолчанию подобраны под Intel Core i9-9900K (8 ядер / 16 потоков, AVX2+FMA,
без AVX-512/VNNI), 64 ГБ RAM, NVMe и канал 1 Гбит/с.
"""

import os

__all__ = [
    "LOGICAL_CPUS", "PHYSICAL_CORES", "WORKERS", "INTRA_THREADS", "DET_SIZE",
    "DET_SIZE_FALLBACK", "DET_THRESH", "NMS_THRESH", "MAX_DIM", "MAX_PIXELS",
    "MAX_DOWNLOAD_BYTES", "ADAFACE_PATH", "ADAFACE_SWAP_RB", "ADAFACE_MAX_BATCH",
    "MAX_FACES_PER_IMAGE", "RETURN_FEATURE_NORM",
    "DET_MODEL_PATH", "MODEL_ROOT", "MODEL_PACK", "ORT_PROVIDERS",
    "JPEG_QUALITY", "MATH_WORKERS", "HNSW_EF_SEARCH",
    "EXACT_PG_FALLBACK", "EXACT_PG_TIMEOUT",
    "DB_POOL_MIN", "DB_POOL_MAX", "DB_SEARCH_POOL_MIN", "DB_SEARCH_POOL_MAX",
    "DB_COMMAND_TIMEOUT", "PG_PARTITION_ROWS", "PG_FANOUT", "PG_FANOUT_CONCURRENCY",
    "PG_LEGACY_PROCESSED_CHECK", "env_int", "env_bool",
]


def env_int(name: str, default: int, lo: int = None, hi: int = None) -> int:
    raw = os.environ.get(name)
    try:
        value = int(raw) if raw not in (None, "") else int(default)
    except ValueError:
        value = int(default)
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        return float(raw) if raw not in (None, "") else float(default)
    except ValueError:
        return float(default)


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "y")


def _allowed_cpus() -> list:
    """CPU, доступные процессу (учитывает taskset / cgroup cpuset в Docker)."""
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


def _physical_cores(cpus: list) -> int:
    """Количество физических ядер среди доступных CPU (без Hyper-Threading)."""
    cores = set()
    for cpu in cpus:
        base = f"/sys/devices/system/cpu/cpu{cpu}/topology"
        try:
            with open(f"{base}/core_id") as f:
                core_id = f.read().strip()
            with open(f"{base}/physical_package_id") as f:
                package_id = f.read().strip()
        except OSError:
            return len(cpus)
        cores.add((package_id, core_id))
    return len(cores) or len(cpus)


_CPUS = _allowed_cpus()
LOGICAL_CPUS = len(_CPUS)
PHYSICAL_CORES = _physical_cores(_CPUS)

# --- Инференс -----------------------------------------------------------------
# Лучшая пропускная способность на CPU: по одному воркеру на физическое ядро,
# каждый воркер — 1 поток ONNX Runtime (без синхронизации и spin-wait).
# Потоки Hyper-Threading остаются под декодирование JPEG, запись кропов,
# event loop и сеть. Подбирается на конкретной машине через bench.py.
# На машинах с >=6 физ. ядрами оставляем 2 ядра под PostgreSQL (HNSW) и exact_search.
# Переменная FACE_WORKERS всегда имеет приоритет.
_DEFAULT_WORKERS = max(1, PHYSICAL_CORES - 2) if PHYSICAL_CORES >= 6 else PHYSICAL_CORES
WORKERS = env_int("FACE_WORKERS", _DEFAULT_WORKERS, lo=1, hi=256)
INTRA_THREADS = env_int("FACE_INTRA_THREADS", 1, lo=1, hi=64)
ORT_PROVIDERS = [p.strip() for p in os.environ.get(
    "FACE_ORT_PROVIDERS", "CPUExecutionProvider").split(",") if p.strip()]

# Размер входа детектора SCRFD (кратен 32). 320 — быстрый режим для массовой
# обработки; для эталона поиска есть повтор на DET_SIZE_FALLBACK.
DET_SIZE = (env_int("FACE_DET_SIZE", 320, lo=128, hi=2048) // 32) * 32
DET_SIZE_FALLBACK = (env_int("FACE_DET_SIZE_FALLBACK", 640, lo=128, hi=2048) // 32) * 32
DET_THRESH = env_float("FACE_DET_THRESH", 0.6)
NMS_THRESH = env_float("FACE_NMS_THRESH", 0.4)

# --- Изображения ------------------------------------------------------------------
MAX_DIM = env_int("FACE_MAX_DIM", 1280, lo=256)
MAX_PIXELS = env_int("FACE_MAX_PIXELS", 100_000_000, lo=1_000_000)  # защита от "pixel bomb"
MAX_DOWNLOAD_BYTES = env_int("FACE_MAX_DOWNLOAD_BYTES", 25 * 1024 * 1024, lo=1024)
JPEG_QUALITY = env_int("FACE_JPEG_QUALITY", 95, lo=1, hi=100)

# --- Модели -----------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ROOT = os.path.expanduser(os.environ.get("FACE_MODEL_ROOT", "~/.insightface"))
MODEL_PACK = os.environ.get("FACE_MODEL_PACK", "buffalo_l")
DET_MODEL_PATH = os.environ.get(
    "FACE_DET_MODEL", os.path.join(MODEL_ROOT, "models", MODEL_PACK, "det_10g.onnx"))


def _default_adaface_path() -> str:
    # Сначала текущая директория (как было раньше), затем папка рядом с core.py
    for candidate in ("adaface.onnx", os.path.join(_HERE, "adaface.onnx")):
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    return os.path.join(_HERE, "adaface.onnx")


ADAFACE_PATH = os.environ.get("FACE_ADAFACE_PATH") or _default_adaface_path()
# Исходный код подавал в AdaFace RGB. Оригинальный AdaFace обучен на BGR —
# но если база эмбеддингов уже набрана в RGB, менять нельзя: старые и новые
# векторы станут несовместимы. Переключать только вместе с переиндексацией.
ADAFACE_SWAP_RB = env_bool("FACE_ADAFACE_RGB", True)
ADAFACE_MAX_BATCH = env_int("FACE_ADAFACE_MAX_BATCH", 16, lo=1, hi=256)
# AdaFace IR-101 стоит ~0.1 с одного ядра на лицо. 0 = без ограничения; N > 0 —
# на фото толпы эмбеддинги считаются только для N лучших по quality лиц.
MAX_FACES_PER_IMAGE = env_int("FACE_MAX_FACES_PER_IMAGE", 0, lo=0)
# Добавлять в результаты "feature_norm" — сырую норму признака AdaFace (для
# анализа). У вашего экспорта она НЕ отражает качество лица (см. core.py).
RETURN_FEATURE_NORM = env_bool("FACE_RETURN_FEATURE_NORM", False)

# --- Пул для кластеризации ------------------------------------------------------
MATH_WORKERS = env_int("FACE_MATH_WORKERS", 2, lo=1, hi=64)

# --- PostgreSQL / pgvector и точный поиск ---------------------------------------
HNSW_EF_SEARCH = env_int("FACE_HNSW_EF_SEARCH", 250, lo=40, hi=1000)
# Перебор в PostgreSQL как запасной вариант, если exact_search.py недоступен. По умолчанию
# ВЫКЛЮЧЕН: читает всю таблицу (на 100 млн строк — минуты на запрос) и вытесняет индекс HNSW
# из памяти, замедляя весь поиск. Включать только на небольших базах (до ~1 млн строк).
EXACT_PG_FALLBACK = env_bool("FACE_EXACT_PG_FALLBACK", False)
EXACT_PG_TIMEOUT = env_int("FACE_EXACT_PG_TIMEOUT", 180, lo=10, hi=1800)
DB_POOL_MIN = env_int("FACE_DB_POOL_MIN", 8, lo=1, hi=128)
DB_POOL_MAX = env_int("FACE_DB_POOL_MAX", 36, lo=2, hi=256)
DB_SEARCH_POOL_MIN = env_int("FACE_DB_SEARCH_POOL_MIN", 2, lo=1, hi=32)
DB_SEARCH_POOL_MAX = env_int("FACE_DB_SEARCH_POOL_MAX", 6, lo=1, hi=64)
DB_COMMAND_TIMEOUT = env_int("FACE_DB_COMMAND_TIMEOUT", 60, lo=5, hi=1800)

# --- Партиционирование таблицы лиц ------------------------------------------------
# Размер партиции (строк) для НОВОЙ таблицы, создаваемой pg_store (RANGE по id). 0 — без партиций.
# Индекс HNSW одной партиции ~2.6 КБ на строку (замер, m=16): партиция должна помещаться в
# maintenance_work_mem при построении (5 млн строк ~ 13 ГБ).
PG_PARTITION_ROWS = env_int("FACE_PG_PARTITION_ROWS", 0, lo=0)
# Поиск по партиционированной таблице: параллельно по партициям (1) или одним запросом к общей (0).
# Замер (8 партиций): параллельно в 3-5 раз быстрее при той же полноте — PostgreSQL обходит
# партиции последовательно.
PG_FANOUT = env_bool("FACE_PG_FANOUT", True)
PG_FANOUT_CONCURRENCY = env_int("FACE_PG_FANOUT_CONCURRENCY", DB_SEARCH_POOL_MAX, lo=1, hi=256)
# Проверять «обработано ли фото» ещё и по самой таблице лиц (для данных, записанных до появления
# таблицы <table>_items). После заполнения _items (docs/DEPLOY.md, 7А.5) можно выключить: на
# партиционированной таблице это проверка индекса в каждой партиции.
PG_LEGACY_PROCESSED_CHECK = env_bool("FACE_PG_LEGACY_PROCESSED_CHECK", True)
