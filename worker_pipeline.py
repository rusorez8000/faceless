# worker_pipeline.py
"""
Абстрактный асинхронный пайплайн воркеров для обработки изображений и
стресс-тестирования поиска под нагрузкой.

Не содержит привязки к источникам данных или предметной области:
  * `PhotoItem(item_key, source_ref, group_key)` — универсальная единица работы;
  * подключаемые фетчеры: `LocalDirFetcher` (файлы с диска), `HttpFetcher`
    (загрузка по URL через `make_http_session` + `DOWNLOAD_SEM`), `SyntheticFetcher`
    (генерация синтетических изображений в памяти);
  * `IngestPipeline` — управляет семафорами (`DOWNLOAD_SEM`, `FACE_SEM`),
    предфильтрацией ключей (`filter_unprocessed_keys`), пулом `FaceEnginePool`,
    пакетной записью (`upsert_faces_batch`) и сбором телеметрии;
  * `run_concurrent_search_probe` — запускает интерактивные поисковые запросы
    параллельно с работающими воркерами (под `SEARCH_SEM` + `DB_SEARCH_SEM`),
    чтобы замерять задержку поиска под реальной нагрузкой железа.
"""

import asyncio
import dataclasses
import logging
import os
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence

import cv2
import numpy as np

from core import get_engine_pool
from semaphors import DB_SEARCH_SEM, DOWNLOAD_SEM, FACE_SEM, SEARCH_SEM

logger = logging.getLogger(__name__)

__all__ = [
    "PhotoItem",
    "PipelineMetrics",
    "LocalDirFetcher",
    "HttpFetcher",
    "SyntheticFetcher",
    "IngestPipeline",
    "run_concurrent_search_probe",
]


@dataclasses.dataclass(slots=True)
class PhotoItem:
    item_key: str
    source_ref: str
    group_key: Optional[str] = None


@dataclasses.dataclass
class PipelineMetrics:
    total_submitted: int = 0
    skipped_existing: int = 0
    downloaded: int = 0
    processed: int = 0
    faces_extracted: int = 0
    faces_saved: int = 0
    errors: int = 0
    download_sec_sum: float = 0.0
    infer_sec_sum: float = 0.0
    db_sec_sum: float = 0.0
    started_at: float = dataclasses.field(default_factory=time.monotonic)
    finished_at: float = 0.0

    @property
    def elapsed_sec(self) -> float:
        end = self.finished_at or time.monotonic()
        return max(1e-6, end - self.started_at)

    def summary(self) -> Dict[str, Any]:
        el = self.elapsed_sec
        return {
            "elapsed_sec": round(el, 3),
            "submitted": self.total_submitted,
            "skipped_existing": self.skipped_existing,
            "processed": self.processed,
            "faces_extracted": self.faces_extracted,
            "faces_saved": self.faces_saved,
            "errors": self.errors,
            "images_per_sec": round(self.processed / el, 2),
            "faces_per_sec": round(self.faces_extracted / el, 2),
            "avg_download_ms": round(1000.0 * self.download_sec_sum / max(1, self.downloaded), 2),
            "avg_infer_ms": round(1000.0 * self.infer_sec_sum / max(1, self.processed), 2),
            "avg_db_ms": round(1000.0 * self.db_sec_sum / max(1, self.processed), 2),
        }


class BytesFetcher(Protocol):
    async def __aenter__(self): ...
    async def __aexit__(self, *exc): ...
    async def fetch(self, item: PhotoItem) -> Optional[bytes]: ...


class LocalDirFetcher:
    """Читает изображения с диска (через asyncio.to_thread, не блокируя event loop)."""

    def __init__(self, concurrency: Optional[int] = None):
        self._sem = asyncio.Semaphore(concurrency or DOWNLOAD_SEM)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def fetch(self, item: PhotoItem) -> Optional[bytes]:
        async with self._sem:
            try:
                return await asyncio.to_thread(self._read_file, item.source_ref)
            except OSError:
                return None

    @staticmethod
    def _read_file(path: str) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    @staticmethod
    def scan_dir(directory: str, limit: int = 0) -> List[PhotoItem]:
        exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        items = []
        for root, _dirs, files in os.walk(directory):
            for fn in sorted(files):
                if fn.lower().endswith(exts):
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, directory)
                    items.append(PhotoItem(item_key=rel, source_ref=full, group_key=os.path.dirname(rel) or "root"))
                    if limit and len(items) >= limit:
                        return items
        return items


class HttpFetcher:
    """Асинхронная загрузка по HTTP с общим DOWNLOAD_SEM и пулом соединений."""

    def __init__(self, concurrency: Optional[int] = None):
        self._sem = asyncio.Semaphore(concurrency or DOWNLOAD_SEM)
        self._session = None

    async def __aenter__(self):
        from download_image import make_http_session
        self._session = make_http_session()
        return self

    async def __aexit__(self, *exc):
        if self._session is not None and not self._session.closed:
            await self._session.close()
        return False

    async def fetch(self, item: PhotoItem) -> Optional[bytes]:
        from download_image import download_image_bytes
        return await download_image_bytes(self._session, item.source_ref, self._sem)


class SyntheticFetcher:
    """Генерирует валидные JPEG-изображения заданного размера в памяти (для нагрузочных тестов)."""

    def __init__(self, width: int = 640, height: int = 480, seed: int = 42):
        rng = np.random.default_rng(seed)
        img = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        self._payload = buf.tobytes() if ok else b""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def fetch(self, item: PhotoItem) -> Optional[bytes]:
        return self._payload


class IngestPipeline:
    """Абстрактный конкурентный пайплайн: предфильтр -> загрузка -> FACE_SEM + EnginePool -> БД."""

    def __init__(
        self,
        store: Any,
        fetcher: BytesFetcher,
        *,
        pool: Any = None,
        save_dir: str = "database_crops",
        face_sem: Optional[asyncio.Semaphore] = None,
        batch_size: int = 64,
        infer_timeout: float = 30.0,
        skip_existing: bool = True,
    ):
        self.store = store
        self.fetcher = fetcher
        self.pool = pool or get_engine_pool()
        self.save_dir = save_dir
        self.face_sem = face_sem or FACE_SEM
        self.batch_size = max(1, int(batch_size))
        self.infer_timeout = float(infer_timeout)
        self.skip_existing = bool(skip_existing)
        os.makedirs(self.save_dir, exist_ok=True)

    async def _process_one(self, item: PhotoItem, idx: int, metrics: PipelineMetrics):
        try:
            t0 = time.monotonic()
            img_bytes = await self.fetcher.fetch(item)
            metrics.download_sec_sum += time.monotonic() - t0
            if not img_bytes:
                return
            metrics.downloaded += 1

            async with self.face_sem:
                t1 = time.monotonic()
                faces = await self.pool.extract_faces(
                    img_bytes, self.save_dir, f"w_{idx}", timeout=self.infer_timeout
                )
                metrics.infer_sec_sum += time.monotonic() - t1

            metrics.processed += 1
            if not faces:
                return
            metrics.faces_extracted += len(faces)

            t2 = time.monotonic()
            saved_ids = await self.store.upsert_faces_batch(
                item.item_key, faces, group_key=item.group_key
            )
            metrics.db_sec_sum += time.monotonic() - t2
            metrics.faces_saved += len(saved_ids)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            metrics.errors += 1
            logger.error("❌ [Pipeline] Ошибка обработки %s (%s): %s",
                         item.item_key, type(e).__name__, e, exc_info=True)

    async def run(self, items: Sequence[PhotoItem]) -> PipelineMetrics:
        metrics = PipelineMetrics(total_submitted=len(items))
        if not items:
            metrics.finished_at = time.monotonic()
            return metrics

        async with self.fetcher:
            for offset in range(0, len(items), self.batch_size):
                chunk = items[offset:offset + self.batch_size]
                if self.skip_existing:
                    unseen = set(await self.store.filter_unprocessed_keys([i.item_key for i in chunk]))
                    todo = [i for i in chunk if i.item_key in unseen]
                    metrics.skipped_existing += len(chunk) - len(todo)
                else:
                    todo = list(chunk)

                if not todo:
                    continue

                await asyncio.gather(
                    *(self._process_one(item, offset + j, metrics) for j, item in enumerate(todo))
                )

        metrics.finished_at = time.monotonic()
        return metrics


async def run_concurrent_search_probe(
    store: Any,
    query_embedding: Sequence[float],
    *,
    query_image_path: Optional[str] = None,
    pool: Any = None,
    mode: str = "hnsw",
    count: int = 3,
    interval_sec: float = 0.5,
    save_dir: str = "search_requests",
) -> Dict[str, Any]:
    """Имитирует интерактивный поиск параллельно с работающими воркерами и замеряет латентность."""
    pool = pool or get_engine_pool()
    os.makedirs(save_dir, exist_ok=True)
    latencies_ms: List[float] = []
    errors: List[str] = []

    for i in range(count):
        if i > 0 and interval_sec > 0:
            await asyncio.sleep(interval_sec)
        t0 = time.monotonic()
        try:
            emb = query_embedding
            if query_image_path:
                async with SEARCH_SEM:
                    ref = await pool.extract_search_face(query_image_path, save_dir, f"probe_{i}")
                if ref and ref.get("embedding") is not None:
                    emb = ref["embedding"]
                    if ref.get("crop_path") and os.path.exists(ref["crop_path"]):
                        try:
                            os.remove(ref["crop_path"])
                        except OSError:
                            pass

            async with DB_SEARCH_SEM:
                if mode == "parallel":
                    await store.search_parallel(emb, limit=100)
                elif mode == "exact_pg":
                    await store.search_exact_pg(emb, limit=100)
                else:
                    await store.search_hnsw(emb, limit=100)
            latencies_ms.append(round((time.monotonic() - t0) * 1000.0, 2))
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}")

    return {
        "mode": mode,
        "probes": count,
        "ok": len(latencies_ms),
        "errors": errors,
        "latencies_ms": latencies_ms,
        "avg_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else None,
        "max_ms": max(latencies_ms) if latencies_ms else None,
    }
