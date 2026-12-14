#exact_search.py
"""
Точный поиск полным перебором — дополнение к HNSW, которое не пропускает ни одного соседа.

HNSW приближённый: ради скорости он может не найти часть ближайших векторов.
Здесь каждый запрос сравнивается со ВСЕМИ векторами базы. Медленнее (проход по
100 млн векторов — десятки секунд), но результат полный.

Хранение по умолчанию — int16 с фиксированной точкой (компонента × 32767): 2 байта на
число, вдвое меньше места и чтения, чем float32. Компоненты единичного вектора лежат
в [-1, 1], ошибка округления каждой ≤ 0.5/32767, поэтому ошибка сходства строго
≤ sqrt(512)·0.5/32767 ≈ 0.00035 (+ 0.00003 на накопление в float32). Поиск идёт с
запасом MARGIN = 0.001 ниже порога: всё, у чего ИСТИННОЕ сходство ≥ порога, попадёт в
результат гарантированно. Сходства в ответе точны до ±0.0004. int16 выбран вместо
float16: та же точность и размер, но преобразование в float32 в 2 раза быстрее.
Для точных значений можно хранить float32 (--dtype float32, вдвое больше места).

Не мешает основному поиску:
* отдельный процесс с низшим приоритетом CPU (nice 19) и диска (ioprio idle);
* прочитанные данные сразу удаляются из кэша ОС (posix_fadvise DONTNEED) —
  проход по сотне гигабайт не вытесняет из памяти горячие данные HNSW / БД;
* ограниченное число потоков (--threads), при желании — отдельные ядра (--cpus).

Один проход по базе обслуживает все накопившиеся запросы сразу.

Запуск сервиса:
    ionice -c3 nice -n19 python exact_search.py serve --store /data/exact --port 8765 --threads 2
Импорт существующих векторов (ids.npy: int64 [N], vecs.npy: float32 [N, 512]):
    python exact_search.py import --store /data/exact --ids ids.npy --vecs vecs.npy
Из приложения: await exact_append(...) при записи новых лиц, await exact_search(...) для поиска.
"""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")       # каждый поток перебора — однопоточный BLAS

import argparse
import asyncio
import concurrent.futures
import ctypes
import glob
import json
import logging
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["VectorStore", "ExactSearcher", "ExactService", "exact_search", "exact_append",
           "exact_delete", "MARGIN_I16", "MARGIN_F32", "lower_priority"]

DIM = 512
I16_SCALE = 32767.0
MARGIN_I16 = 1e-3     # > 2x доказуемой границы ошибки int16 (3.5e-4 + 3e-5 накопление)
MARGIN_F32 = 1e-4     # > 3x худшей ошибки накопления float32 на 512 слагаемых (~3e-5)
TILE_ROWS = 16_384    # плитка, помещающаяся в кэш: преобразование + GEMM без лишних проходов по RAM
DEFAULT_URL = os.environ.get("FACE_EXACT_URL", "http://127.0.0.1:8765")


# =============================================================================
# Хранилище
# =============================================================================

def _normalize(vecs, dim: int):
    v = np.asarray(vecs, dtype=np.float32)
    if v.ndim == 1:
        v = v[None, :]
    if v.ndim != 2 or v.shape[1] != dim:
        raise ValueError(f"ожидаются векторы [N, {dim}], получено {v.shape}")
    n = np.linalg.norm(v, axis=1, keepdims=True)
    ok = np.isfinite(v).all(axis=1) & (n[:, 0] > 1e-12)
    v = np.divide(v, n, out=np.zeros_like(v), where=n > 1e-12)
    return v, ok


def _npy_data_offset(f):
    """Смещение начала данных в .npy (после заголовка)."""
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
    else:
        shape, _, dtype = np.lib.format.read_array_header_2_0(f)
    return f.tell(), shape, dtype


def _atomic_save(path: str, arr: np.ndarray):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class VectorStore:
    """Append-only хранилище: сегменты seg_*.vec.npy (int16 ×32767 или float32, [N, 512])
    и seg_*.ids.npy (int64). Сегмент виден читателям только целиком (атомарная запись).
    Новые векторы копятся в памяти и сбрасываются сегментом каждые flush_rows штук
    (или по flush()); поиск видит и несброшенный буфер."""

    def __init__(self, root: str, dim: int = DIM, dtype: str = "int16", flush_rows: int = 50_000):
        self.root = root
        os.makedirs(root, exist_ok=True)
        meta_path = os.path.join(root, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.dim, self.dtype = int(meta["dim"]), np.dtype(meta["dtype"])
        else:
            self.dim, self.dtype = int(dim), np.dtype(dtype)
            if self.dtype not in (np.int16, np.float32):
                raise ValueError("dtype: int16 или float32")
            tmp = meta_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"dim": self.dim, "dtype": self.dtype.name}, f)
            os.replace(tmp, meta_path)
        self.margin = MARGIN_I16 if self.dtype == np.int16 else MARGIN_F32
        self.scale = 1.0 / I16_SCALE if self.dtype == np.int16 else 1.0
        self.flush_rows = int(flush_rows)
        self._lock = threading.Lock()
        self._buf_ids, self._buf_vecs = [], []
        self._seq = 0

    # ---------------------------------------------------------------- запись
    def append(self, ids, vecs) -> int:
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        v, ok = _normalize(vecs, self.dim)
        if len(ids) != len(v):
            raise ValueError("число ids и векторов не совпадает")
        if not ok.all():
            logger.warning("Пропущено %d векторов с NaN/Inf/нулевой нормой", int((~ok).sum()))
            ids, v = ids[ok], v[ok]
        with self._lock:
            self._buf_ids.append(ids)
            self._buf_vecs.append(self._encode(v))
            pending = sum(len(x) for x in self._buf_ids)
        if pending >= self.flush_rows:
            self.flush()
        return len(ids)

    def _encode(self, v: np.ndarray) -> np.ndarray:
        if self.dtype == np.int16:
            return np.round(np.clip(v, -1.0, 1.0) * I16_SCALE).astype(np.int16)
        return v.astype(np.float32)

    def flush(self) -> int:
        with self._lock:
            if not self._buf_ids:
                return 0
            ids = np.concatenate(self._buf_ids)
            vecs = np.concatenate(self._buf_vecs)
            self._seq += 1
            name = f"seg_{time.time_ns():020d}_{os.getpid()}_{self._seq:06d}"
            # сначала ids, затем векторы: читатель берёт сегмент только при наличии .vec
            _atomic_save(os.path.join(self.root, name + ".ids.npy"), ids)
            _atomic_save(os.path.join(self.root, name + ".vec.npy"), vecs)
            self._buf_ids, self._buf_vecs = [], []
        return len(ids)

    def delete(self, ids) -> int:
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        with self._lock:
            merged = np.union1d(self.deleted(), ids)
            _atomic_save(os.path.join(self.root, "deleted.npy"), merged)
        return len(ids)

    # ---------------------------------------------------------------- чтение
    def deleted(self) -> np.ndarray:
        path = os.path.join(self.root, "deleted.npy")
        return np.load(path) if os.path.exists(path) else np.empty(0, dtype=np.int64)

    def segments(self) -> list:
        out = []
        for vec in sorted(glob.glob(os.path.join(self.root, "seg_*.vec.npy"))):
            ids = vec[:-len(".vec.npy")] + ".ids.npy"
            if os.path.exists(ids):
                out.append((vec, ids))
        return out

    def pending(self):
        with self._lock:
            if not self._buf_ids:
                return None
            return np.concatenate(self._buf_ids), np.concatenate(self._buf_vecs)

    def count(self) -> int:
        n = 0
        for vec, _ in self.segments():
            with open(vec, "rb") as f:
                n += _npy_data_offset(f)[1][0]
        p = self.pending()
        return n + (len(p[0]) if p else 0)

    def compact(self, target_rows: int = 2_000_000) -> int:
        """Склеивает мелкие сегменты в крупные (меньше файлов — быстрее проход).
        Безопасно при работающем поиске: читатель держит открытые файлы."""
        segs = self.segments()
        groups, cur, cur_n = [], [], 0
        for vec, ids in segs:
            with open(vec, "rb") as f:
                n = _npy_data_offset(f)[1][0]
            if n >= target_rows:
                continue
            cur.append((vec, ids))
            cur_n += n
            if cur_n >= target_rows:
                groups.append(cur)
                cur, cur_n = [], 0
        if len(cur) > 1:
            groups.append(cur)
        merged = 0
        for g in groups:
            ids = np.concatenate([np.load(i) for _, i in g])
            vecs = np.concatenate([np.load(v) for v, _ in g])
            name = os.path.basename(g[0][0])[:-len(".vec.npy")] + "_c"
            _atomic_save(os.path.join(self.root, name + ".ids.npy"), ids)
            _atomic_save(os.path.join(self.root, name + ".vec.npy"), vecs)
            for vec, idf in g:
                os.remove(vec)
                os.remove(idf)
            merged += len(g)
        return merged


# =============================================================================
# Перебор
# =============================================================================

def _drop_cache(fd: int, offset: int, length: int):
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def lower_priority(cpus=None):
    """nice 19 + приоритет диска idle (Linux) + опционально только указанные ядра."""
    try:
        os.nice(19)
    except OSError:
        pass
    try:   # ioprio_set(IOPRIO_WHO_PROCESS, 0, IOPRIO_CLASS_IDLE << 13); 251 — x86-64
        import platform
        if platform.system() == "Linux" and platform.machine() == "x86_64":
            ctypes.CDLL(None, use_errno=True).syscall(251, 1, 0, 3 << 13)
    except Exception:  # noqa: BLE001 — только оптимизация
        pass
    if cpus:
        try:
            os.sched_setaffinity(0, set(cpus))
        except (AttributeError, OSError):
            pass


def _select(s, ids_chunk, los, ks, margin, out):
    """Отбор кандидатов из матрицы сходств s [M, rows] (строка на запрос)."""
    m = s.shape[0]
    thr_only = [j for j in range(m) if not ks[j]]
    if thr_only:                                    # все запросы «по порогу» — одной операцией
        sub = s if len(thr_only) == m else s[thr_only]
        lo = np.asarray([los[j] for j in thr_only], dtype=np.float32)[:, None]
        rr, cc = np.nonzero(sub >= lo)
        if rr.size:
            vals = sub[rr, cc]
            ids_sel = np.asarray(ids_chunk)[cc]
            for r in np.unique(rr):
                sel = rr == r
                out.append((thr_only[r], ids_sel[sel], vals[sel]))
    for j in range(m):
        k = ks[j]
        if not k:
            continue
        row, lo = s[j], los[j]
        if len(row) > k:
            kth = np.partition(row, len(row) - k)[len(row) - k]
            sel = np.nonzero(row >= max(lo, kth - 2 * margin))[0]
        else:
            sel = np.nonzero(row >= lo)[0]
        if sel.size:
            out.append((j, np.asarray(ids_chunk)[sel], row[sel].copy()))


_tls = threading.local()


def _buffer(name: str, nbytes: int) -> np.ndarray:
    """Переиспользуемый буфер на поток/процесс: без повторных page fault на сотни МБ."""
    buf = getattr(_tls, name, None)
    if buf is None or buf.nbytes < nbytes:
        buf = np.empty(nbytes, dtype=np.uint8)
        setattr(_tls, name, buf)
    return buf[:nbytes]


def _scan_range(vec_path, ids_path, start, end, qs, los, ks, margin, drop_cache):
    """Перебор строк [start, end) одного сегмента. Работает и в отдельном процессе."""
    out = []
    with open(vec_path, "rb") as f:
        off, shape, dtype = _npy_data_offset(f)
        dt = np.dtype(dtype)
        dim = shape[1]
        rows = end - start
        nbytes = rows * dim * dt.itemsize
        buf = _buffer("read", nbytes)
        view = memoryview(buf)
        pos = off + start * dim * dt.itemsize
        got = 0
        while got < nbytes:
            r = os.preadv(f.fileno(), [view[got:]], pos + got)
            if r <= 0:
                raise IOError(f"неожиданный конец файла {vec_path}")
            got += r
        if drop_cache:
            _drop_cache(f.fileno(), pos, nbytes)
    arr = buf.view(dt).reshape(rows, dim)
    ids = np.load(ids_path, mmap_mode="r")[start:end]
    x32 = (_buffer("tile", TILE_ROWS * dim * 4).view(np.float32).reshape(TILE_ROWS, dim)
           if dt != np.float32 else None)
    for t0 in range(0, rows, TILE_ROWS):            # плитки в кэше процессора
        t1 = min(rows, t0 + TILE_ROWS)
        if x32 is None:
            xs = arr[t0:t1]
        else:
            xs = x32[:t1 - t0]
            np.copyto(xs, arr[t0:t1])               # int16 -> float32 (точно)
        _select(qs @ xs.T, ids[t0:t1], los, ks, margin, out)
    return out, rows


class ExactSearcher:
    """Полный перебор по VectorStore. threshold — все совпадения со сходством ≥ порога;
    top_k — k лучших (плюс всё, что в пределах погрешности хранения от k-го).

    mode="process" (по умолчанию): воркеры — отдельные процессы. Так перебор
    масштабируется по ядрам: в одном процессе потоки упираются в GIL и во внутреннюю
    блокировку OpenBLAS (замерено: 4 потока ≈ 1 поток). mode="thread" — для
    встраивания и тестов."""

    def __init__(self, store: VectorStore, threads: int = 2, chunk_rows: int = 131_072,
                 drop_cache: bool = True, mode: str = "process"):
        self.store = store
        self.threads = max(1, int(threads))
        self.chunk_rows = int(chunk_rows)
        self.drop_cache = drop_cache
        self.mode = mode
        self._pool = None
        self.last_stats = {}

    def _executor(self):
        if self._pool is None:
            if self.mode == "process":
                import multiprocessing
                self._pool = concurrent.futures.ProcessPoolExecutor(
                    self.threads, mp_context=multiprocessing.get_context("spawn"))
            else:
                self._pool = concurrent.futures.ThreadPoolExecutor(self.threads)
        return self._pool

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def search(self, queries, threshold=None, top_k=None):
        """queries: [M, D] или [D]; threshold и top_k — число или список по запросам
        (None = не задано). -> список (по запросу) из (ids int64, sims float32) по убыванию:
        все записи со сходством ≥ threshold и/или k лучших (+ равные k-му в пределах погрешности)."""
        q, ok = _normalize(queries, self.store.dim)
        m = len(q)
        margin = self.store.margin
        thr = list(threshold) if isinstance(threshold, (list, tuple, np.ndarray)) else [threshold] * m
        kk = list(top_k) if isinstance(top_k, (list, tuple, np.ndarray)) else [top_k] * m
        if len(thr) != m or len(kk) != m:
            raise ValueError("threshold/top_k: по значению на запрос")
        if any(t is None and not k for t, k in zip(thr, kk)):
            raise ValueError("для каждого запроса нужен threshold и/или top_k")
        los = [-np.inf if t is None else float(t) - margin for t in thr]
        ks = [int(k) if k else 0 for k in kk]
        qs = q * np.float32(self.store.scale)       # масштаб int16 переносим в запрос: без лишнего прохода
        t0 = time.perf_counter()

        segs = self.store.segments()
        units = []
        for vec_path, ids_path in segs:
            with open(vec_path, "rb") as f:
                n = _npy_data_offset(f)[1][0]
            for s0 in range(0, n, self.chunk_rows):
                units.append((vec_path, ids_path, s0, min(n, s0 + self.chunk_rows)))
        pend = self.store.pending()

        results = [[] for _ in range(m)]
        scanned = 0
        ex = self._executor()
        futs = [ex.submit(_scan_range, *u, qs, los, ks, margin, self.drop_cache) for u in units]
        for fut in futs:
            out, n = fut.result()
            scanned += n
            for j, i, v in out:
                results[j].append((i, v))
        if pend is not None:
            out = []
            _select(qs @ pend[1].astype(np.float32).T, pend[0], los, ks, margin, out)
            scanned += len(pend[0])
            for j, i, v in out:
                results[j].append((i, v))

        deleted = self.store.deleted()
        final = []
        for j in range(m):
            if not ok[j] or not results[j]:
                final.append((np.empty(0, np.int64), np.empty(0, np.float32)))
                continue
            ids = np.concatenate([r[0] for r in results[j]])
            sims = np.concatenate([r[1] for r in results[j]])
            if deleted.size:
                keep = ~np.isin(ids, deleted)
                ids, sims = ids[keep], sims[keep]
            order = np.argsort(-sims, kind="stable")
            ids, sims = ids[order], sims[order]
            # повторно отправленный id (повтор после сбоя) — в выдаче один раз, с лучшим сходством
            _, first = np.unique(ids, return_index=True)
            if len(first) < len(ids):
                keep = np.sort(first)
                ids, sims = ids[keep], sims[keep]
            k = ks[j]
            if k and len(sims) > k:
                cut = np.searchsorted(-sims, -(sims[k - 1] - 2 * margin), side="right")
                ids, sims = ids[:cut], sims[:cut]
            final.append((ids, sims))
        dt = time.perf_counter() - t0
        self.last_stats = {"vectors": scanned, "queries": m, "seconds": round(dt, 3),
                           "vectors_per_s": int(scanned / dt) if dt > 0 else 0,
                           "segments": len(segs), "margin": margin}
        return final


# =============================================================================
# Сервис (aiohttp): отдельный процесс, пакетирует запросы в один проход
# =============================================================================

class ExactService:
    def __init__(self, store: VectorStore, searcher: ExactSearcher, max_batch: int = 256,
                 flush_seconds: float = 30.0):
        self.store = store
        self.searcher = searcher
        self.max_batch = max_batch
        self.flush_seconds = flush_seconds
        self._pending = []
        self._wake = None
        self._executor = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="exact-scan")

    async def _scan_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            await self._wake.wait()
            self._wake.clear()
            while self._pending:
                batch, self._pending = self._pending[:self.max_batch], self._pending[self.max_batch:]
                q = np.vstack([b[0] for b in batch])
                try:
                    res = await loop.run_in_executor(
                        self._executor, self.searcher.search, q,
                        [b[1] for b in batch], [b[2] for b in batch])
                except Exception as e:  # noqa: BLE001
                    for b in batch:
                        if not b[3].done():
                            b[3].set_exception(e)
                    continue
                stats = dict(self.searcher.last_stats)
                for b, (ids, sims) in zip(batch, res):
                    if not b[3].done():
                        b[3].set_result((ids, sims, stats))

    async def _flush_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(self.flush_seconds)
            await loop.run_in_executor(None, self.store.flush)

    def app(self):
        from aiohttp import web

        async def search(request):
            body = await request.json()
            vecs = body.get("embeddings") or [body["embedding"]]
            thr = body.get("threshold", 0.28)
            k = body.get("top_k")
            if thr is None and not k:
                return web.json_response({"error": "нужен threshold и/или top_k"}, status=400)
            futs = []
            for v in vecs:
                fut = asyncio.get_running_loop().create_future()
                self._pending.append((np.asarray(v, np.float32)[None, :], thr, k, fut))
                futs.append(fut)
            self._wake.set()
            out = []
            stats = {}
            for fut in futs:
                ids, sims, stats = await fut
                out.append([{"id": int(i), "similarity": round(float(s), 4)} for i, s in zip(ids, sims)])
            return web.json_response({"results": out, "stats": stats,
                                      "precision": "±0.0004" if self.store.dtype == np.int16 else "±0.00003"})

        async def append(request):
            body = await request.json()
            n = await asyncio.get_running_loop().run_in_executor(
                None, self.store.append, body["ids"], body["embeddings"])
            return web.json_response({"appended": n})

        async def delete(request):
            body = await request.json()
            return web.json_response({"deleted": self.store.delete(body["ids"])})

        async def flush(request):
            n = await asyncio.get_running_loop().run_in_executor(None, self.store.flush)
            return web.json_response({"flushed": n})

        async def compact(request):
            # в том же однопоточном executor, что и проходы: никогда не идёт одновременно с поиском
            n = await asyncio.get_running_loop().run_in_executor(self._executor, self.store.compact)
            return web.json_response({"merged_segments": n})

        async def stats(request):
            n = await asyncio.get_running_loop().run_in_executor(None, self.store.count)
            return web.json_response({"vectors": n, "segments": len(self.store.segments()),
                                      "dtype": self.store.dtype.name, "queued": len(self._pending),
                                      "last_scan": self.searcher.last_stats})

        async def on_startup(app):
            self._wake = asyncio.Event()
            self._tasks = [asyncio.create_task(self._scan_loop()),
                           asyncio.create_task(self._flush_loop())]

        async def on_cleanup(app):
            for task in self._tasks:
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self.store.flush()
            self.searcher.close()

        app = web.Application(client_max_size=256 * 1024 * 1024)
        app.router.add_post("/search", search)
        app.router.add_post("/append", append)
        app.router.add_post("/delete", delete)
        app.router.add_post("/flush", flush)
        app.router.add_post("/compact", compact)
        app.router.add_get("/stats", stats)
        app.on_startup.append(on_startup)
        app.on_cleanup.append(on_cleanup)
        return app


# =============================================================================
# Клиент для основного приложения
# =============================================================================

async def exact_search(session, embedding, threshold: float = 0.28, top_k: int = None,
                       url: str = None, timeout: float = 900):
    """Полный поиск: все записи со сходством ≥ threshold (и/или top_k лучших).
    -> [{"id": int, "similarity": float}, ...] по убыванию сходства."""
    import aiohttp
    async with session.post(f"{url or DEFAULT_URL}/search",
                            json={"embedding": list(map(float, embedding)),
                                  "threshold": threshold, "top_k": top_k},
                            timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
        resp.raise_for_status()
        return (await resp.json())["results"][0]


async def exact_append(session, ids, embeddings, url: str = None):
    """Добавить новые лица (id из вашей БД + эмбеддинг) — вызывать там же, где запись в БД/HNSW."""
    async with session.post(f"{url or DEFAULT_URL}/append",
                            json={"ids": [int(i) for i in ids],
                                  "embeddings": [list(map(float, e)) for e in embeddings]}) as resp:
        resp.raise_for_status()
        return (await resp.json())["appended"]


async def exact_delete(session, ids, url: str = None):
    async with session.post(f"{url or DEFAULT_URL}/delete", json={"ids": [int(i) for i in ids]}) as resp:
        resp.raise_for_status()
        return (await resp.json())["deleted"]


# =============================================================================
# CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="HTTP-сервис точного поиска (отдельный процесс)")
    s.add_argument("--store", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--threads", type=int, default=2, help="процессов перебора; каждый занимает ~1 ядро (не мешать HNSW: 1–3)")
    s.add_argument("--cpus", default="", help="ядра для процесса, напр. 6,7,14,15")
    s.add_argument("--dtype", choices=["int16", "float32"], default="int16")

    i = sub.add_parser("import", help="импорт векторов из .npy (ids int64 [N], vecs float32 [N, 512])")
    i.add_argument("--store", required=True)
    i.add_argument("--ids", required=True)
    i.add_argument("--vecs", required=True)
    i.add_argument("--dtype", choices=["int16", "float32"], default="int16")
    i.add_argument("--batch", type=int, default=1_000_000)

    c = sub.add_parser("compact", help="склеить мелкие сегменты (при остановленном сервисе; "
                                       "на работающем — POST /compact)")
    c.add_argument("--store", required=True)

    st = sub.add_parser("stats", help="число векторов и сегментов")
    st.add_argument("--store", required=True)

    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "serve":
        from aiohttp import web
        lower_priority([int(x) for x in args.cpus.split(",") if x.strip()])
        store = VectorStore(args.store, dtype=args.dtype)
        svc = ExactService(store, ExactSearcher(store, threads=args.threads))
        logger.info("Точный поиск: %s, %d векторов, %s", args.store, store.count(), store.dtype.name)
        web.run_app(svc.app(), host=args.host, port=args.port)
    elif args.cmd == "import":
        store = VectorStore(args.store, dtype=args.dtype, flush_rows=args.batch)
        ids = np.load(args.ids, mmap_mode="r")
        vecs = np.load(args.vecs, mmap_mode="r")
        for s0 in range(0, len(ids), args.batch):
            store.append(ids[s0:s0 + args.batch], vecs[s0:s0 + args.batch])
            store.flush()
            logger.info("импортировано %d / %d", min(len(ids), s0 + args.batch), len(ids))
    elif args.cmd == "compact":
        logger.info("склеено сегментов: %d", VectorStore(args.store).compact())
    elif args.cmd == "stats":
        store = VectorStore(args.store)
        print(json.dumps({"vectors": store.count(), "segments": len(store.segments()),
                          "dtype": store.dtype.name}))


if __name__ == "__main__":
    main()
