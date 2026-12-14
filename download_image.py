#download_image.py

import asyncio
import logging
import os

import aiohttp

import face_config as cfg
from semaphors import DOWNLOAD_SEM, FACE_SEM  # noqa: F401 — единые объекты на всё приложение

CPU_CORES = cfg.LOGICAL_CPUS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CROPS_DIR = os.path.join(BASE_DIR, "database_crops")
os.makedirs(CROPS_DIR, exist_ok=True)

_DEFAULT_TIMEOUT = aiohttp.ClientTimeout(total=10, connect=3, sock_read=5)
_CHUNK = 256 * 1024


def make_http_session(**kwargs) -> aiohttp.ClientSession:
    """ClientSession, настроенная под массовую загрузку картинок.

    * пул соединений под DOWNLOAD_SEM, keep-alive, кэш DNS на 5 минут;
    * не больше 8 соединений на один хост (CDN режут агрессивных клиентов).
    Использование: async with make_http_session() as session: ...
    """
    connector = aiohttp.TCPConnector(
        limit=DOWNLOAD_SEM * 2,
        limit_per_host=cfg.env_int("FACE_DOWNLOAD_PER_HOST", 8, lo=1),
        ttl_dns_cache=300,
        enable_cleanup_closed=True,
    )
    kwargs.setdefault("timeout", _DEFAULT_TIMEOUT)
    return aiohttp.ClientSession(connector=connector, **kwargs)


async def download_image_bytes(session: aiohttp.ClientSession, url: str, sem: asyncio.Semaphore,
                               max_bytes: int = None):
    """Асинхронное скачивание изображения. bytes или None.

    Ответ читается с ограничением размера (по умолчанию 25 МБ,
    FACE_MAX_DOWNLOAD_BYTES): раньше resp.read() мог затянуть в память файл
    любого размера.
    """
    max_bytes = cfg.MAX_DOWNLOAD_BYTES if max_bytes is None else max_bytes
    async with sem:
        try:
            async with session.get(url, timeout=_DEFAULT_TIMEOUT) as resp:
                if resp.status != 200:
                    return None
                if resp.content_length is not None and resp.content_length > max_bytes:
                    logging.debug("Download skipped (too large: %s bytes) for %s",
                                  resp.content_length, url[:80])
                    return None
                buf = bytearray()
                async for chunk in resp.content.iter_chunked(_CHUNK):
                    buf += chunk
                    if len(buf) > max_bytes:
                        logging.debug("Download aborted (> %s bytes) for %s", max_bytes, url[:80])
                        return None
                return bytes(buf) if buf else None
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — сеть: любой сбой = пропуск картинки
            logging.debug("Download error for %s: %s", url[:80], e)
    return None


async def extract_faces_safe(engine, img_bytes: bytes, save_dir: str, prefix: str, timeout: float = 30.0) -> list:
    """Параллельное извлечение лиц через пул независимых движков.

    Аргумент engine оставлен для совместимости и не используется.
    """
    from core import get_engine_pool
    pool = get_engine_pool()
    return await pool.extract_faces(img_bytes, save_dir, prefix, timeout=timeout)
