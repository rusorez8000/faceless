#semaphors.py

import os
import logging
import asyncio
import concurrent.futures
import multiprocessing
import cv2
import numpy as np

# uvloop как основной event loop (для скорости)
import uvloop
asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

# Отключаем внутренние потоки OpenCV
cv2.setNumThreads(0)

# Пул процессов для тяжелых CPU-операций
MATH_POOL = concurrent.futures.ProcessPoolExecutor(max_workers=2)

# Семафоры параллелизма
_cpu_analysis_sem = asyncio.Semaphore(4)
DOWNLOAD_SEM = 45
FACE_SEM = asyncio.Semaphore(4)
SEARCH_SEM = asyncio.Semaphore(1)
