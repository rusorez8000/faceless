#semaphors.py
"""
Общие лимиты параллелизма приложения.

Значения согласованы с пулом движков (face_config.WORKERS) — раньше здесь и в
download_image.py были РАЗНЫЕ объекты FACE_SEM, и суммарный параллелизм
удваивался. Теперь download_image импортирует семафоры отсюда.
"""

import asyncio
import logging
import warnings

import face_config as cfg
from face_math import get_math_pool

# uvloop как основной event loop (для скорости), если установлен.
# На Python 3.12+ надёжнее запускать приложение через uvloop.run(main()).
try:
    import uvloop
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    logging.getLogger(__name__).info("uvloop не установлен — используется стандартный asyncio")


def __getattr__(name):
    # Один общий пул процессов на всё приложение, создаётся при первом обращении
    if name == "MATH_POOL":
        return get_math_pool()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Семафоры параллелизма
_cpu_analysis_sem = asyncio.Semaphore(4)

# Одновременных скачиваний. 1 Гбит/с с запасом покрывает ~50 параллельных
# загрузок; узкое место — CPU-инференс, а не сеть.
DOWNLOAD_SEM = cfg.env_int("FACE_DOWNLOAD_CONCURRENCY", 45, lo=1)

# x2 от числа воркеров: пока одни фото в инференсе, следующие уже скачаны и ждут —
# ядра не простаивают. Реальный параллелизм CPU всё равно ограничивает пул.
FACE_SEM = asyncio.Semaphore(cfg.env_int("FACE_SEM", cfg.WORKERS * 2, lo=1))
SEARCH_SEM = asyncio.Semaphore(1)
# Ограничение одновременных тяжёлых поисковых запросов к PostgreSQL
DB_SEARCH_SEM = asyncio.Semaphore(cfg.env_int("FACE_DB_SEARCH_CONCURRENCY", 2, lo=1))
