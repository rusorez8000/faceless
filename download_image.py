#download_image.py

import asyncio
import logging
import os
import multiprocessing
import hashlib
import time
import aiohttp

CPU_CORES = multiprocessing.cpu_count()

# ОПТИМИЗИРОВАННЫЕ РАЗМЕРЫ ПАКЕТОВ / СЕМАФОРЫ
DOWNLOAD_SEM = 45
FACE_SEM = asyncio.Semaphore(4)  # параллелизм инференса под 4 движка

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CROPS_DIR = os.path.join(BASE_DIR, "database_crops")
os.makedirs(CROPS_DIR, exist_ok=True)


async def download_image_bytes(session: aiohttp.ClientSession, url: str, sem: asyncio.Semaphore) -> bytes:
    """Асинхронное скачивание изображения с оптимизацией"""
    async with sem:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10, connect=3)) as resp:
                if resp.status == 200:
                    return await resp.read()
        except Exception as e:
            logging.debug(f"Download error for {url[:50]}: {e}")
    return None


async def extract_faces_safe(engine, img_bytes: bytes, save_dir: str, prefix: str, timeout: float = 30.0) -> list:
    """Параллельное извлечение лиц через пул независимых движков"""
    from core import get_engine_pool
    pool = get_engine_pool()
    return await pool.extract_faces(img_bytes, save_dir, prefix, timeout=timeout)

