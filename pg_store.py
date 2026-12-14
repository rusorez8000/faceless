# pg_store.py
"""
Хранение и поиск 512-мерных эмбеддингов в PostgreSQL + pgvector.

* раздельные пулы соединений: `pool` — массовая запись воркеров, `search_pool` —
  интерактивный поиск (поиск не ждёт освобождения соединений от записи);
* `SET LOCAL hnsw.ef_search` внутри транзакции — настройки не утекают в пул;
* запись лиц одного фото — одна транзакция под `pg_advisory_xact_lock(item_key)`:
  один SELECT строк этого фото (по btree-индексу item_key), сравнение в numpy,
  одна многострочная вставка. Не зависит от выбора планом HNSW-индекса;
* таблица `<table>_items` — какие фото уже обработаны, ВКЛЮЧАЯ фото без лиц
  (иначе они скачиваются и прогоняются через нейросеть при каждом запуске);
* синхронизация с `exact_search.py` через таблицу-очередь `<table>_exact_outbox`:
  запись в очередь — в той же транзакции, что и вставка лица; фоновая задача
  досылает, пока не получится (недоступность сервиса не теряет векторы);
* двухфазный поиск: результаты HNSW сразу, точный перебор — по готовности;
* партиционированные таблицы (у каждой партиции свой HNSW): поиск параллельно по
  партициям с объединением в приложении (PostgreSQL сам обходит их последовательно —
  замер: в 3–5 раз медленнее при той же полноте); партиции без готового HNSW пропускаются
  и указываются в ответе; для таблиц, созданных pg_store, партиции создаются заранее;
* `InMemoryVectorStore` — заглушка с тем же async API для бенчмарков без PostgreSQL.
"""

import asyncio
import hashlib
import logging
import os
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import face_config as cfg
from face_math import cluster_contacts, intersect_clusters, get_math_pool

try:
    from semaphors import _cpu_analysis_sem
except ImportError:
    _cpu_analysis_sem = asyncio.Semaphore(4)

try:
    import asyncpg
    from pgvector.asyncpg import register_vector
except ImportError:
    asyncpg = None
    register_vector = None

logger = logging.getLogger(__name__)

__all__ = [
    "VectorStore",
    "InMemoryVectorStore",
    "advisory_lock_key",
]

DEFAULT_MATCH_THRESHOLD = 0.4          # косинусное РАССТОЯНИЕ: < 0.4 (сходство > 0.6) — то же лицо в том же фото
HNSW_AUTO_BUILD_MAX_ROWS = 1_000_000   # выше — HNSW при старте не строим (часы, блокировка)


def advisory_lock_key(item_key: str) -> int:
    """Детерминированный 60-битный ключ для pg_advisory_xact_lock."""
    return int(hashlib.md5(item_key.encode("utf-8")).hexdigest()[:15], 16)


def _np(v) -> np.ndarray:
    """Вектор из БД -> numpy float32. pgvector-python >= 0.3 отдаёт объект Vector, а не ndarray."""
    if hasattr(v, "to_numpy"):
        v = v.to_numpy()
    return np.asarray(v, dtype=np.float32).reshape(-1)


def _unit(v) -> np.ndarray:
    v = _np(v)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _remove_files(paths: Sequence[str]):
    for p in paths:
        if p:
            try:
                os.remove(p)
            except OSError:
                pass


def _merge_search(hnsw_rows, hnsw_error, exact_rows, exact_backend, exact_error, limit) -> Dict[str, Any]:
    merged: Dict[int, Dict[str, Any]] = {}
    for r in hnsw_rows:
        rec = dict(r)
        rec["match_source"] = "hnsw"
        merged[int(r["id"])] = rec
    exact_only = 0
    for r in exact_rows:
        fid = int(r["id"])
        if fid in merged:
            merged[fid]["match_source"] = "both"
            if float(r.get("similarity", 0.0)) > float(merged[fid].get("similarity", 0.0)):
                merged[fid]["similarity"] = r["similarity"]
        else:
            rec = dict(r)
            rec["match_source"] = "exact"
            merged[fid] = rec
            exact_only += 1
    results = sorted(merged.values(), key=lambda x: float(x.get("similarity", 0.0)), reverse=True)[:limit]
    return {
        "results": results,
        "hnsw_count": len(hnsw_rows),
        "exact_count": len(exact_rows),
        "exact_only_count": exact_only,
        "exact_backend": exact_backend,
        "exact_error": exact_error,
        "hnsw_error": hnsw_error,
        "exact_pending": False,
    }


class VectorStore:
    """Асинхронное хранилище 512-мерных эмбеддингов на PostgreSQL + pgvector."""

    def __init__(
        self,
        dsn: Optional[str] = None,
        *,
        user: Optional[str] = None,
        password: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        database: Optional[str] = None,
        table_name: str = "face_vectors",
        exact_url: Optional[str] = None,
        exact_enabled: Optional[bool] = None,
        partition_rows: Optional[int] = None,
    ):
        self._dsn = dsn or os.getenv("PG_DSN")
        self._user = user or os.getenv("DB_USER", "postgres")
        self._password = password or os.getenv("DB_PASS", "postgres")
        self._host = host or os.getenv("DB_HOST", "localhost")
        self._port = int(port or os.getenv("DB_PORT", "5432"))
        self._database = database or os.getenv("DB_NAME", "faceless_bench")
        if not table_name.replace("_", "").isalnum():
            raise ValueError(f"Недопустимое имя таблицы: {table_name!r}")
        self.table = table_name
        self.items_table = f"{table_name}_items"
        self.outbox_table = f"{table_name}_exact_outbox"

        self.pool = None
        self.search_pool = None
        self._exact_url = (exact_url or os.getenv("FACE_EXACT_URL", "http://127.0.0.1:8765")).rstrip("/")
        self._exact_enabled = cfg.env_bool("FACE_EXACT_ENABLED", True) if exact_enabled is None else bool(exact_enabled)
        self._exact_pg_fallback = cfg.EXACT_PG_FALLBACK
        self._exact_pg_timeout = float(cfg.EXACT_PG_TIMEOUT)
        self._hnsw_ef_search = cfg.HNSW_EF_SEARCH
        self._exact_backoff_sec = float(cfg.env_int("FACE_EXACT_BACKOFF_SEC", 30, lo=1, hi=600))
        self._exact_backoff_until = 0.0
        self._exact_session = None
        self._exact_sync_task = None
        self._bg_tasks = set()
        # партиционирование
        self._partition_rows = int(cfg.PG_PARTITION_ROWS if partition_rows is None else partition_rows)
        self._fanout = cfg.PG_FANOUT
        self._fanout_concurrency = cfg.PG_FANOUT_CONCURRENCY
        self._legacy_check = cfg.PG_LEGACY_PROCESSED_CHECK
        self._partitioned = False
        self._managed_partitions = False
        self._leaves = None
        self._leaves_at = 0.0
        self._skip_warned_at = 0.0
        self._partition_task = None

    def _connect_kwargs(self) -> dict:
        if self._dsn:
            return {"dsn": self._dsn}
        return {
            "user": self._user,
            "password": self._password,
            "host": self._host,
            "port": self._port,
            "database": self._database,
        }

    def _get_search_pool(self):
        return self.search_pool if self.search_pool is not None else self.pool

    def _get_exact_session(self):
        import aiohttp
        if self._exact_session is None or self._exact_session.closed:
            connector = aiohttp.TCPConnector(limit=16, ttl_dns_cache=300, enable_cleanup_closed=True)
            self._exact_session = aiohttp.ClientSession(connector=connector)
        return self._exact_session

    def _is_exact_circuit_open(self) -> bool:
        return time.monotonic() < self._exact_backoff_until

    def _trip_exact_circuit(self):
        self._exact_backoff_until = time.monotonic() + self._exact_backoff_sec

    def _reset_exact_circuit(self):
        self._exact_backoff_until = 0.0

    def _keep(self, task: asyncio.Task) -> asyncio.Task:
        """Держим ссылку на фоновую задачу, чтобы её не собрал сборщик мусора."""
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    # --- Подключение и схема --------------------------------------------------

    async def connect(self, ensure_schema: bool = True, ensure_hnsw: bool = False,
                      exact_sync: bool = True):
        """Создаёт пулы соединений (pool + search_pool) и при необходимости схему.

        exact_sync=True (по умолчанию) при включённом exact_search запускает фоновую
        досылку очереди (start_exact_sync) — иначе очередь будет только расти.

        ensure_hnsw=True строит HNSW-индекс, только если его нет и в таблице меньше
        HNSW_AUTO_BUILD_MAX_ROWS строк (CONCURRENTLY — без блокировки записи). На большой
        таблице индекс строится отдельно, вручную (часы; docs/DEPLOY.md).
        """
        if asyncpg is None or register_vector is None:
            raise RuntimeError("Для VectorStore требуются пакеты asyncpg и pgvector")

        server_settings = {
            "tcp_keepalives_idle": "60",
            "tcp_keepalives_interval": "10",
            "tcp_keepalives_count": "6",
        }
        conn_kw = self._connect_kwargs()

        retries = 5
        for attempt in range(1, retries + 1):
            try:
                boot = await asyncpg.connect(command_timeout=60, server_settings=server_settings, **conn_kw)
                try:
                    has_ext = await boot.fetchval("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
                    if not has_ext:
                        try:
                            await boot.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                        except asyncpg.InsufficientPrivilegeError as e:
                            raise RuntimeError("Расширение pgvector не установлено, а у пользователя нет прав "
                                               "на CREATE EXTENSION. Выполните от суперпользователя: "
                                               "CREATE EXTENSION vector;") from e
                finally:
                    await boot.close()

                async def init_conn(connection):
                    await register_vector(connection)

                self.pool = await asyncpg.create_pool(
                    init=init_conn,
                    min_size=cfg.DB_POOL_MIN,
                    max_size=cfg.DB_POOL_MAX,
                    max_queries=5000,
                    max_inactive_connection_lifetime=600,
                    command_timeout=cfg.DB_COMMAND_TIMEOUT,
                    server_settings=server_settings,
                    **conn_kw,
                )
                self.search_pool = await asyncpg.create_pool(
                    init=init_conn,
                    min_size=cfg.DB_SEARCH_POOL_MIN,
                    max_size=cfg.DB_SEARCH_POOL_MAX,
                    max_queries=5000,
                    max_inactive_connection_lifetime=600,
                    command_timeout=max(180, int(self._exact_pg_timeout)),
                    server_settings=server_settings,
                    **conn_kw,
                )
                logger.info(
                    "✅ [VectorStore] Подключено (pool=%d..%d, search_pool=%d..%d)",
                    cfg.DB_POOL_MIN, cfg.DB_POOL_MAX, cfg.DB_SEARCH_POOL_MIN, cfg.DB_SEARCH_POOL_MAX,
                )
                break
            except RuntimeError:
                raise
            except Exception as e:
                logger.error("❌ [VectorStore] Ошибка подключения (%s): %s (попытка %d/%d)",
                             type(e).__name__, e, attempt, retries)
                if attempt == retries:
                    raise
                await asyncio.sleep(3)

        if ensure_schema:
            await self._ensure_schema()
        await self._detect_partitioning()
        if self._managed_partitions:
            await self.ensure_partitions()
            self._partition_task = asyncio.create_task(self._partition_loop())
        if ensure_hnsw:
            await self._ensure_hnsw()
        if exact_sync and self._exact_enabled:
            self.start_exact_sync()

    # --- Партиции --------------------------------------------------------------

    async def _detect_partitioning(self):
        async with self.pool.acquire() as conn:
            kind = await conn.fetchval("SELECT relkind FROM pg_class WHERE oid = to_regclass($1)", self.table)
            if isinstance(kind, bytes):
                kind = kind.decode()
            self._partitioned = kind == "p"
            self._managed_partitions = False
            if self._partitioned and self._partition_rows > 0:
                names = [r["relname"] for r in await conn.fetch(
                    "SELECT c.relname FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
                    "WHERE i.inhparent = $1::regclass", self.table)]
                pattern = re.compile(rf"^{re.escape(self.table)}_p\d{{5}}$")
                # управляем только «своей» схемой (RANGE по id, имена <table>_pNNNNN)
                self._managed_partitions = all(pattern.match(n) for n in names)
                if not self._managed_partitions:
                    logger.warning("⚠️ [VectorStore] %s разбита на партиции не pg_store — новые партиции "
                                   "создавайте сами (иначе вставка упадёт за границей последней).", self.table)

    async def ensure_partitions(self, spare: int = 2) -> int:
        """Создаёт партиции заранее: текущую и ещё `spare` следующих (RANGE по id, по
        partition_rows строк). Новые партиции получают HNSW-индекс от родительской таблицы
        (пустые — мгновенно). Возвращает число созданных."""
        r = self._partition_rows
        if not (self._partitioned and self._managed_partitions and r > 0):
            return 0
        t = self.table
        created = 0
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1);", advisory_lock_key(f"partitions:{t}"))
                last = await conn.fetchval(
                    "SELECT COALESCE(pg_sequence_last_value(pg_get_serial_sequence($1, 'id')), 0);", t)
                existing = {row["relname"] for row in await conn.fetch(
                    "SELECT c.relname FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
                    "WHERE i.inhparent = $1::regclass", t)}
                k_cur = max(0, (int(last) - 1) // r) if last else 0
                for k in range(0, k_cur + spare + 1):
                    name = f"{t}_p{k:05d}"
                    if name in existing:
                        continue
                    await conn.execute(f"CREATE TABLE {name} PARTITION OF {t} "
                                       f"FOR VALUES FROM ({k * r + 1}) TO ({(k + 1) * r + 1});")
                    await conn.execute(f"ALTER TABLE {name} ALTER COLUMN embedding SET STORAGE PLAIN;")
                    created += 1
        if created:
            self._leaves = None
            logger.info("✅ [VectorStore] Создано партиций: %d (%s, по %d строк)", created, t, r)
        return created

    async def _partition_loop(self, interval: float = 300.0):
        while True:
            await asyncio.sleep(interval)
            try:
                await self.ensure_partitions()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                logger.warning("⚠️ [VectorStore] ensure_partitions: %s: %s", type(e).__name__, e)

    async def leaf_partitions(self, max_age: float = 60.0) -> List[Dict[str, Any]]:
        """Конечные партиции таблицы: name, rows (оценка), has_hnsw (валидный HNSW-индекс)."""
        if self._leaves is not None and time.monotonic() - self._leaves_at < max_age:
            return self._leaves
        rows = await self._get_search_pool().fetch(
            """
            SELECT c.oid::regclass::text AS name, c.reltuples::bigint AS rows,
                   EXISTS (SELECT 1 FROM pg_index x
                           JOIN pg_class ic ON ic.oid = x.indexrelid
                           JOIN pg_am am ON am.oid = ic.relam
                           WHERE x.indrelid = c.oid AND am.amname = 'hnsw'
                             AND x.indisvalid AND x.indisready) AS has_hnsw
            FROM pg_partition_tree($1::regclass) t
            JOIN pg_class c ON c.oid = t.relid
            WHERE t.isleaf
            ORDER BY 1;
            """,
            self.table,
        )
        self._leaves = [dict(r) for r in rows]
        self._leaves_at = time.monotonic()
        return self._leaves

    async def _ensure_schema(self):
        t = self.table
        async with self.pool.acquire() as conn:
            existed = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", t)
            partitioned_new = not existed and self._partition_rows > 0
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {t} (
                    id BIGSERIAL NOT NULL,
                    item_key TEXT NOT NULL,
                    group_key TEXT,
                    crop_path TEXT,
                    quality_score REAL DEFAULT 0.0,
                    embedding vector(512) NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (id)
                ){" PARTITION BY RANGE (id)" if partitioned_new else ""};
            """)
            if partitioned_new:
                # HNSW на родительской таблице: каждая партиция получает СВОЙ индекс (пустая —
                # мгновенно), строится и живёт в памяти отдельно от остальных.
                await conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{t}_hnsw ON {t} "
                    f"USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);")
            elif not existed:
                # Вектор 512 x float32 = 2 КБ: по умолчанию PostgreSQL выносит его в TOAST, и
                # каждое чтение вектора — лишнее обращение. PLAIN хранит его в строке:
                # перебор в 3.6 раза быстрее, таблица на 5% меньше (замер, pgvector 0.6).
                await conn.execute(f"ALTER TABLE {t} ALTER COLUMN embedding SET STORAGE PLAIN;")
            else:
                storage = await conn.fetchval(
                    "SELECT attstorage FROM pg_attribute WHERE attrelid = $1::regclass AND attname = 'embedding'", t)
                if isinstance(storage, bytes):          # тип "char" asyncpg отдаёт как bytes
                    storage = storage.decode()
                if storage != "p":
                    logger.info("ℹ️ [VectorStore] %s.embedding хранится в TOAST (storage=%s). Для ускорения "
                                "см. docs/DEPLOY.md, раздел PostgreSQL (STORAGE PLAIN).", t, storage)
            await conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{t}_item_key ON {t} (item_key);")
            await conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{t}_group_key ON {t} (group_key);")
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.items_table} (
                    item_key TEXT PRIMARY KEY,
                    faces INTEGER NOT NULL DEFAULT 0,
                    processed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.outbox_table} (
                    seq BIGSERIAL PRIMARY KEY,
                    face_id BIGINT NOT NULL,
                    op CHAR(1) NOT NULL
                );
            """)

    async def _ensure_hnsw(self):
        t = self.table
        if self._partitioned:
            logger.info("ℹ️ [VectorStore] %s разбита на партиции: HNSW по партициям строится "
                        "tools/pg_partitions.py build-indexes (по одной, в рамках памяти).", t)
            return
        async with self.pool.acquire() as conn:
            has = await conn.fetchval(
                "SELECT 1 FROM pg_indexes WHERE tablename = $1 AND indexdef ILIKE '%USING hnsw%'", t)
            if has:
                return
            rows = await conn.fetchval("SELECT reltuples::bigint FROM pg_class WHERE oid = $1::regclass", t)
            if rows is not None and rows > HNSW_AUTO_BUILD_MAX_ROWS:
                logger.error("❌ [VectorStore] HNSW-индекса на %s нет, а строк ~%d. Автоматически не строю "
                             "(часы). Постройте вручную: docs/DEPLOY.md, раздел PostgreSQL.", t, rows)
                return
            await conn.execute(
                f"CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_{t}_hnsw "
                f"ON {t} USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);",
                timeout=6 * 3600,
            )

    async def close(self):
        if self._partition_task is not None:
            self._partition_task.cancel()
            await asyncio.gather(self._partition_task, return_exceptions=True)
            self._partition_task = None
        if self._exact_sync_task is not None:
            self._exact_sync_task.cancel()
            await asyncio.gather(self._exact_sync_task, return_exceptions=True)
            self._exact_sync_task = None
        if self._bg_tasks:
            tasks = list(self._bg_tasks)
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._bg_tasks.clear()
        if self._exact_session is not None and not self._exact_session.closed:
            await self._exact_session.close()
            self._exact_session = None
        if self.search_pool is not None:
            await self.search_pool.close()
            self.search_pool = None
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    # --- Синхронизация с exact_search.py (через таблицу-очередь) ---------------

    async def sync_exact_append(self, ids: Sequence[int], embeddings: Sequence[Sequence[float]]):
        """Прямая отправка в exact_search (без очереди). Обычно не нужна: запись лиц сама
        ставит их в очередь, а start_exact_sync() досылает."""
        if not self._exact_enabled or not ids:
            return
        from exact_search import exact_append
        await asyncio.wait_for(exact_append(self._get_exact_session(), list(ids), list(embeddings),
                                            url=self._exact_url), timeout=60.0)

    async def sync_exact_delete(self, ids: Sequence[int]):
        if not self._exact_enabled or not ids:
            return
        from exact_search import exact_delete
        await asyncio.wait_for(exact_delete(self._get_exact_session(), list(ids), url=self._exact_url),
                               timeout=60.0)

    async def exact_sync_once(self, batch: int = 2000) -> int:
        """Отправляет в exact_search одну порцию из очереди. Возвращает число обработанных
        записей очереди. При ошибке сети записи остаются в очереди (повтор позже)."""
        if not self._exact_enabled:
            return 0
        from exact_search import exact_append, exact_delete
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                rows = await conn.fetch(
                    f"""
                    SELECT o.seq, o.face_id, o.op, f.embedding
                    FROM {self.outbox_table} o
                    LEFT JOIN {self.table} f ON f.id = o.face_id AND o.op = 'a'
                    ORDER BY o.seq
                    LIMIT $1
                    FOR UPDATE OF o SKIP LOCKED;
                    """,
                    int(batch),
                )
                if not rows:
                    return 0
                add_ids, add_embs, del_ids = [], [], []
                for r in rows:
                    if r["op"] == "a":
                        if r["embedding"] is not None:       # уже удалённое лицо — пропускаем
                            add_ids.append(int(r["face_id"]))
                            add_embs.append(_np(r["embedding"]))
                    else:
                        del_ids.append(int(r["face_id"]))
                session = self._get_exact_session()
                if add_ids:
                    await asyncio.wait_for(exact_append(session, add_ids, add_embs, url=self._exact_url), 60.0)
                if del_ids:                                   # после добавлений: удаление «побеждает»
                    await asyncio.wait_for(exact_delete(session, del_ids, url=self._exact_url), 60.0)
                await conn.execute(f"DELETE FROM {self.outbox_table} WHERE seq = ANY($1::bigint[]);",
                                   [int(r["seq"]) for r in rows])
        return len(rows)

    def start_exact_sync(self, interval: float = 1.0, batch: int = 2000):
        """Запускает фоновую досылку очереди в exact_search (вызвать один раз после connect)."""
        if not self._exact_enabled or self._exact_sync_task is not None:
            return
        self._exact_sync_task = asyncio.create_task(self._exact_sync_loop(interval, batch))

    async def _exact_sync_loop(self, interval: float, batch: int):
        delay = interval
        last_log = 0.0
        while True:
            try:
                n = await self.exact_sync_once(batch)
                delay = interval
                if n < batch:
                    await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as e:   # noqa: BLE001 — сервис недоступен: ждём и повторяем
                if time.monotonic() - last_log > 60:
                    logger.warning("⚠️ [ExactSync] exact_search недоступен (%s: %s), очередь сохранена, "
                                   "повтор через %.0f с", type(e).__name__, e, delay)
                    last_log = time.monotonic()
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)

    async def exact_outbox_size(self) -> int:
        return int(await self.pool.fetchval(f"SELECT count(*) FROM {self.outbox_table};"))

    # --- Ингест и дедупликация -----------------------------------------------

    async def filter_unprocessed_keys(self, item_keys: Sequence[str]) -> List[str]:
        """Отсеивает уже обработанные item_key (включая фото без лиц) одним запросом."""
        if not item_keys:
            return []
        unique_keys = list(dict.fromkeys(item_keys))
        legacy = (f"AND NOT EXISTS (SELECT 1 FROM {self.table} f WHERE f.item_key = u.k)"
                  if self._legacy_check else "")
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT u.k
                FROM unnest($1::text[]) AS u(k)
                WHERE NOT EXISTS (SELECT 1 FROM {self.items_table} i WHERE i.item_key = u.k)
                  {legacy};
                """,
                unique_keys,
            )
        todo = {r["k"] for r in rows}
        return [k for k in unique_keys if k in todo]

    async def mark_processed(self, item_key: str, faces: int = 0):
        """Отметить фото обработанным (в т.ч. без лиц), чтобы не обрабатывать повторно."""
        await self.pool.execute(
            f"""
            INSERT INTO {self.items_table} (item_key, faces) VALUES ($1, $2)
            ON CONFLICT (item_key) DO UPDATE SET faces = EXCLUDED.faces, processed_at = NOW();
            """,
            item_key, int(faces),
        )

    async def upsert_faces_batch(
        self,
        item_key: str,
        faces_data: Sequence[Dict[str, Any]],
        group_key: Optional[str] = None,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    ) -> List[int]:
        """Сохранение лиц одного фото в одной транзакции под advisory lock (по item_key).

        Если в этом фото уже есть похожее лицо (косинусное расстояние < match_threshold) —
        оставляется версия с большим quality_score, кроп проигравшей удаляется.
        Возвращает id сохранённых (вставленных или обновлённых) лиц. Фото отмечается
        обработанным; при включённом exact_search лица ставятся в очередь синхронизации.
        """
        if not faces_data:
            return []
        try:
            return await self._upsert_once(item_key, faces_data, group_key, match_threshold)
        except Exception as e:
            # id вышел за границу последней партиции: создать партиции и повторить один раз
            if self._managed_partitions and "no partition of relation" in str(e):
                logger.warning("⚠️ [VectorStore] Нет партиции для новой строки — создаю заранее и повторяю")
                await self.ensure_partitions()
                return await self._upsert_once(item_key, faces_data, group_key, match_threshold)
            raise

    async def _upsert_once(self, item_key, faces_data, group_key, match_threshold) -> List[int]:
        lock_key = advisory_lock_key(item_key)
        files_to_delete: List[str] = []
        new_faces = [(np.asarray(f["embedding"], dtype=np.float32).reshape(-1),
                      float(f.get("quality", 0.0)), f.get("crop_path")) for f in faces_data]

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1);", lock_key)
                existing = await conn.fetch(
                    f"SELECT id, quality_score, crop_path, embedding FROM {self.table} WHERE item_key = $1;",
                    item_key,
                )
                recs = [{"id": int(r["id"]), "q": float(r["quality_score"] or 0.0), "crop": r["crop_path"],
                         "v": _unit(r["embedding"]), "emb": None, "dirty": False} for r in existing]
                touched: List[dict] = []
                for raw, q, crop in new_faces:
                    v = _unit(raw)
                    best = None
                    if recs:
                        sims = np.fromiter((float(r["v"] @ v) for r in recs), dtype=np.float32, count=len(recs))
                        j = int(sims.argmax())
                        if 1.0 - float(sims[j]) < match_threshold:
                            best = recs[j]
                    if best is None:
                        rec = {"id": None, "q": q, "crop": crop, "v": v, "emb": raw, "dirty": True}
                        recs.append(rec)
                        touched.append(rec)
                    elif q > best["q"]:
                        if best["crop"] and best["crop"] != crop:
                            files_to_delete.append(best["crop"])
                        best.update(q=q, crop=crop, v=v, emb=raw, dirty=True)
                        if not any(t is best for t in touched):     # по идентичности: в dict — numpy
                            touched.append(best)
                    elif crop and crop != best["crop"]:
                        files_to_delete.append(crop)

                gk = group_key or item_key
                inserts = [r for r in touched if r["id"] is None]
                if inserts:
                    values, args = [], []
                    for i, r in enumerate(inserts):
                        b = 5 * i
                        values.append(f"(${b + 1}, ${b + 2}, ${b + 3}, ${b + 4}, ${b + 5})")
                        args += [item_key, gk, r["crop"], r["q"], r["emb"]]
                    new_ids = await conn.fetch(
                        f"INSERT INTO {self.table} (item_key, group_key, crop_path, quality_score, embedding) "
                        f"VALUES {', '.join(values)} RETURNING id;",
                        *args,
                    )
                    for r, row in zip(inserts, new_ids):
                        r["id"] = int(row["id"])
                inserted = {id(r) for r in inserts}
                for r in touched:
                    if id(r) in inserted:
                        continue
                    await conn.execute(
                        f"""
                        UPDATE {self.table}
                        SET embedding = $1, crop_path = $2, quality_score = $3,
                            group_key = COALESCE($4, group_key)
                        WHERE id = $5;
                        """,
                        r["emb"], r["crop"], r["q"], group_key, r["id"],
                    )
                saved = [r["id"] for r in touched]
                await conn.execute(
                    f"""
                    INSERT INTO {self.items_table} (item_key, faces) VALUES ($1, $2)
                    ON CONFLICT (item_key) DO UPDATE SET faces = EXCLUDED.faces, processed_at = NOW();
                    """,
                    item_key, len(recs),
                )
                if saved and self._exact_enabled:
                    await conn.execute(
                        f"INSERT INTO {self.outbox_table} (face_id, op) SELECT unnest($1::bigint[]), 'a';",
                        saved,
                    )

        if files_to_delete:
            await asyncio.to_thread(_remove_files, files_to_delete)
        return saved

    async def upsert_face(
        self,
        item_key: str,
        face_data: Dict[str, Any],
        group_key: Optional[str] = None,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    ) -> Optional[int]:
        ids = await self.upsert_faces_batch(
            item_key, [face_data], group_key=group_key, match_threshold=match_threshold
        )
        return ids[0] if ids else None

    # --- Поиск (HNSW, Exact Service, PostgreSQL Exact SeqScan, Parallel) -----

    async def _hnsw_query(self, relation: str, q: np.ndarray, limit: int, max_distance: float):
        ef_search = max(int(self._hnsw_ef_search), int(limit))
        async with self._get_search_pool().acquire() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL hnsw.ef_search = {ef_search};")
                await conn.execute("SET LOCAL enable_seqscan = off;")
                rows = await conn.fetch(
                    f"""
                    SELECT id, item_key, group_key, crop_path, quality_score, created_at,
                           1 - (embedding <=> $1) AS similarity
                    FROM {relation}
                    WHERE embedding <=> $1 < $2
                    ORDER BY embedding <=> $1 ASC
                    LIMIT $3;
                    """,
                    q, float(max_distance), int(limit),
                )
        return [dict(r) for r in rows]

    async def _search_hnsw_info(self, embedding, limit: int = 200, max_distance: float = 0.59):
        q = np.asarray(embedding, dtype=np.float32)
        if not (self._partitioned and self._fanout):
            return await self._hnsw_query(self.table, q, limit, max_distance), {"partitions": 1, "skipped": []}

        for attempt in (1, 2):
            leaves = await self.leaf_partitions()
            # партиция без индекса, но с данными — пропуск (иначе PostgreSQL прочитает её целиком);
            # rows <= 0 — пустая или ещё не проанализированная: запрос к ней дешёвый
            indexed = [x["name"] for x in leaves if x["has_hnsw"] or x["rows"] <= 0]
            skipped = [x["name"] for x in leaves if not x["has_hnsw"] and x["rows"] > 0]
            sem = asyncio.Semaphore(self._fanout_concurrency)

            async def one(name):
                async with sem:
                    return await self._hnsw_query(name, q, limit, max_distance)
            try:
                parts = await asyncio.gather(*(one(n) for n in indexed))
                break
            except Exception as e:
                # партицию удалили/переименовали после кэширования списка — обновить и повторить
                if attempt == 1 and asyncpg is not None and isinstance(e, asyncpg.UndefinedTableError):
                    self._leaves = None
                    continue
                raise
        if skipped and time.monotonic() - self._skip_warned_at > 600:
            self._skip_warned_at = time.monotonic()
            logger.warning("⚠️ [VectorStore] HNSW-поиск пропускает партиции без готового индекса: %s "
                           "(их покрывает точный поиск; индексы: tools/pg_partitions.py build-indexes)",
                           ", ".join(skipped))
        rows = [r for part in parts for r in part]
        rows.sort(key=lambda r: float(r["similarity"]), reverse=True)
        return rows[:limit], {"partitions": len(indexed), "skipped": skipped}

    async def search_hnsw(
        self,
        embedding: Sequence[float],
        limit: int = 200,
        max_distance: float = 0.59,
    ) -> List[Dict[str, Any]]:
        """Быстрый поиск по HNSW-индексу на выделенном search_pool с SET LOCAL.

        ef_search поднимается до limit: HNSW в pgvector возвращает не больше ef_search строк.
        На партиционированной таблице — параллельно по партициям (FACE_PG_FANOUT=1)."""
        rows, _ = await self._search_hnsw_info(embedding, limit=limit, max_distance=max_distance)
        return rows

    async def search_exact_pg(
        self,
        embedding: Sequence[float],
        threshold: float = 0.41,
        limit: int = 200,
        timeout: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Точный перебор без HNSW прямо в PostgreSQL.

        ВНИМАНИЕ: читает всю таблицу. На 100 млн строк это минуты на запрос и вытеснение
        индекса HNSW из памяти. Для больших баз использовать exact_search.py."""
        max_dist = max(0.0, min(2.0, 1.0 - float(threshold)))
        eff_timeout = min(float(timeout), self._exact_pg_timeout) if timeout else self._exact_pg_timeout
        async with self._get_search_pool().acquire() as conn:
            async with conn.transaction():
                await conn.execute("SET LOCAL enable_indexscan = off;")
                await conn.execute("SET LOCAL enable_bitmapscan = off;")
                await conn.execute("SET LOCAL enable_seqscan = on;")
                rows = await conn.fetch(
                    f"""
                    SELECT id, item_key, group_key, crop_path, quality_score, created_at,
                           1 - (embedding <=> $1) AS similarity
                    FROM {self.table}
                    WHERE embedding <=> $1 < $2
                    ORDER BY embedding <=> $1 ASC
                    LIMIT $3;
                    """,
                    np.asarray(embedding, dtype=np.float32), max_dist, int(limit), timeout=eff_timeout,
                )
        out = []
        for r in rows:
            rec = dict(r)
            rec["match_source"] = "exact"
            out.append(rec)
        return out

    async def fetch_by_ids(
        self,
        id_sim_pairs: Sequence[Tuple[int, float]],
        match_source: str = "exact",
    ) -> List[Dict[str, Any]]:
        if not id_sim_pairs:
            return []
        ids = [int(i) for i, _ in id_sim_pairs]
        sim_map = {int(i): float(s) for i, s in id_sim_pairs}
        async with self._get_search_pool().acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT id, item_key, group_key, crop_path, quality_score, created_at
                FROM {self.table}
                WHERE id = ANY($1::bigint[]);
                """,
                ids,
            )
        by_id = {int(r["id"]): dict(r) for r in rows}
        ordered = []
        for fid in ids:
            rec = by_id.get(fid)
            if rec is not None:
                rec["similarity"] = sim_map[fid]
                rec["match_source"] = match_source
                ordered.append(rec)
        return ordered

    async def _search_exact_with_backend(
        self,
        embedding: Sequence[float],
        threshold: float = 0.41,
        limit: int = 200,
        timeout: float = 900.0,
    ) -> Tuple[List[Dict[str, Any]], str]:
        service_err = None
        if self._exact_enabled and not self._is_exact_circuit_open():
            try:
                from exact_search import exact_search
                hits = await exact_search(
                    self._get_exact_session(),
                    embedding,
                    threshold=threshold,
                    top_k=limit,
                    url=self._exact_url,
                    timeout=timeout,
                )
                self._reset_exact_circuit()
                if not hits:
                    return [], "service"
                pairs = [(h["id"], h["similarity"]) for h in hits[:limit]]
                return await self.fetch_by_ids(pairs, match_source="exact"), "service"
            except asyncio.CancelledError:
                raise
            except Exception as e:
                service_err = f"{type(e).__name__}: {e}"
                self._trip_exact_circuit()
                if not self._exact_pg_fallback:
                    raise
        elif self._exact_enabled:
            service_err = "circuit open"

        if self._exact_pg_fallback:
            logger.info(
                "ℹ️ [ExactSearch] Демон %s недоступен (%s) — перебор в PostgreSQL (без HNSW).",
                self._exact_url, service_err or "disabled",
            )
            rows = await self.search_exact_pg(embedding, threshold=threshold, limit=limit, timeout=timeout)
            return rows, "postgres_seqscan"

        raise RuntimeError(service_err or "FACE_EXACT_ENABLED=0")

    async def search_exact(
        self,
        embedding: Sequence[float],
        threshold: float = 0.41,
        limit: int = 200,
        timeout: float = 900.0,
    ) -> List[Dict[str, Any]]:
        rows, _ = await self._search_exact_with_backend(
            embedding, threshold=threshold, limit=limit, timeout=timeout
        )
        return rows

    async def _exact_or_error(self, embedding, threshold, limit, timeout):
        try:
            rows, backend = await self._search_exact_with_backend(
                embedding, threshold=threshold, limit=limit, timeout=timeout)
            return list(rows), backend, None
        except asyncio.CancelledError:
            raise
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.warning("⚠️ [ParallelSearch] Точный поиск недоступен (%s), возвращаем HNSW.", err)
            return [], "none", err

    async def search_parallel(
        self,
        embedding: Sequence[float],
        limit: int = 200,
        exact_threshold: float = 0.41,
        exact_timeout: float = 900.0,
        wait_exact: bool = True,
    ) -> Dict[str, Any]:
        """HNSW + точный перебор, объединённые и дедуплицированные по id.

        wait_exact=True — дождаться обоих (время ответа = время точного перебора, на 100 млн —
        десятки секунд). wait_exact=False — сразу вернуть результаты HNSW (exact_pending=True)
        и задачу "exact_task", которая вернёт полный объединённый результат.
        """
        can_exact = self._exact_enabled or self._exact_pg_fallback
        exact_coro = self._exact_or_error(embedding, exact_threshold, limit, exact_timeout) if can_exact else None
        exact_task = self._keep(asyncio.create_task(exact_coro)) if exact_coro else None

        hnsw_error = None
        hnsw_info = {"partitions": 0, "skipped": []}
        try:
            hnsw_rows, hnsw_info = await self._search_hnsw_info(embedding, limit=limit)
            hnsw_rows = list(hnsw_rows)
        except asyncio.CancelledError:
            if exact_task:
                exact_task.cancel()
            raise
        except Exception as e:
            hnsw_error = f"{type(e).__name__}: {e}"
            logger.error("❌ [ParallelSearch] HNSW ошибка: %s", hnsw_error, exc_info=e)
            hnsw_rows = []

        async def finish():
            if exact_task is None:
                res = _merge_search(hnsw_rows, hnsw_error, [], "none", "FACE_EXACT_ENABLED=0", limit)
            else:
                rows, backend, err = await exact_task
                res = _merge_search(hnsw_rows, hnsw_error, rows, backend, err, limit)
            res["hnsw_partitions"] = hnsw_info["partitions"]
            res["hnsw_partitions_skipped"] = hnsw_info["skipped"]
            return res

        if wait_exact:
            return await finish()
        partial = _merge_search(hnsw_rows, hnsw_error, [], "pending", None, limit)
        partial["hnsw_partitions"] = hnsw_info["partitions"]
        partial["hnsw_partitions_skipped"] = hnsw_info["skipped"]
        partial["exact_pending"] = exact_task is not None
        partial["exact_task"] = self._keep(asyncio.create_task(finish()))
        return partial

    # --- Графовая кластеризация совместных появлений (face_math + MATH_POOL) -

    async def cluster_cooccurrences(
        self,
        target_embedding: Sequence[float],
        target_threshold: float = 0.45,
        cluster_threshold: float = 0.29,
        max_groups: int = 500,
    ) -> List[List[Dict[str, Any]]]:
        """Находит все записи с общим group_key и кластеризует соседние эмбеддинги в MATH_POOL."""
        target_distance = 1.0 - float(target_threshold)
        target = np.asarray(target_embedding, dtype=np.float32)
        # ближайшие max_groups лиц цели (на партиционированной таблице — параллельно по партициям)
        target_rows, _ = await self._search_hnsw_info(target, limit=int(max_groups),
                                                      max_distance=target_distance + 1e-6)
        group_keys = list(dict.fromkeys(r["group_key"] for r in target_rows if r["group_key"]))
        if not group_keys:
            return []
        async with self._get_search_pool().acquire() as conn:
            neighbor_rows = await conn.fetch(
                f"""
                SELECT id, item_key, group_key, crop_path, quality_score, embedding
                FROM {self.table}
                WHERE group_key = ANY($1::text[])
                  AND (embedding <=> $2) > $3;
                """,
                group_keys, target, target_distance,
            )

        if not neighbor_rows:
            return []

        faces_dicts = []
        for r in neighbor_rows:
            d = dict(r)
            d["embedding"] = _np(d["embedding"])
            faces_dicts.append(d)

        loop = asyncio.get_running_loop()
        async with _cpu_analysis_sem:
            return await loop.run_in_executor(
                get_math_pool(),
                cluster_contacts,
                faces_dicts,
                float(cluster_threshold),
            )

    async def find_mutual_clusters(
        self,
        emb_a: Sequence[float],
        emb_b: Sequence[float],
        target_threshold: float = 0.45,
        cluster_threshold: float = 0.29,
    ) -> List[Dict[str, Any]]:
        """Находит пересечения кластеров совместных появлений для двух эталонных векторов."""
        clusters_a, clusters_b = await asyncio.gather(
            self.cluster_cooccurrences(emb_a, target_threshold, cluster_threshold),
            self.cluster_cooccurrences(emb_b, target_threshold, cluster_threshold),
        )
        if not clusters_a or not clusters_b:
            return []
        loop = asyncio.get_running_loop()
        async with _cpu_analysis_sem:
            return await loop.run_in_executor(
                get_math_pool(),
                intersect_clusters,
                clusters_a,
                clusters_b,
                float(cluster_threshold),
            )

    async def cleanup_near_duplicates(self, days: int = 1, threshold: float = 0.35, chunk: int = 500) -> int:
        """Удаляет почти-дубликаты за последние N дней внутри одинаковых item_key.

        Обрабатывает только фото, где за период больше одного лица, порциями по `chunk`
        item_key (без загрузки всех строк в память), под теми же advisory lock, что и запись."""
        async with self.pool.acquire() as conn:
            key_rows = await conn.fetch(
                f"""
                SELECT item_key FROM {self.table}
                WHERE created_at >= NOW() - ($1::int * INTERVAL '1 day')
                GROUP BY item_key HAVING count(*) > 1;
                """,
                int(days),
            )
        keys = sorted(r["item_key"] for r in key_rows)
        deleted_total = 0
        for start in range(0, len(keys), chunk):
            part = keys[start:start + chunk]
            to_delete_ids, to_delete_crops = [], []
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock(k) FROM unnest($1::bigint[]) AS k;",
                        sorted(advisory_lock_key(k) for k in part),
                    )
                    rows = await conn.fetch(
                        f"""
                        SELECT id, item_key, quality_score, crop_path, embedding
                        FROM {self.table}
                        WHERE item_key = ANY($1::text[])
                          AND created_at >= NOW() - ($2::int * INTERVAL '1 day')
                        ORDER BY item_key, quality_score DESC;
                        """,
                        part, int(days),
                    )
                    by_key: Dict[str, List[Any]] = defaultdict(list)
                    for r in rows:
                        by_key[r["item_key"]].append(r)
                    for key_rows_ in by_key.values():
                        kept: List[np.ndarray] = []
                        for r in key_rows_:
                            v = _unit(r["embedding"])
                            if any(1.0 - float(v @ kv) < threshold for kv in kept):
                                to_delete_ids.append(int(r["id"]))
                                if r["crop_path"]:
                                    to_delete_crops.append(r["crop_path"])
                            else:
                                kept.append(v)
                    if to_delete_ids:
                        await conn.execute(f"DELETE FROM {self.table} WHERE id = ANY($1::bigint[]);", to_delete_ids)
                        if self._exact_enabled:
                            await conn.execute(
                                f"INSERT INTO {self.outbox_table} (face_id, op) SELECT unnest($1::bigint[]), 'd';",
                                to_delete_ids,
                            )
            if to_delete_crops:
                await asyncio.to_thread(_remove_files, to_delete_crops)
            deleted_total += len(to_delete_ids)
        return deleted_total


class InMemoryVectorStore:
    """In-memory заглушка с тем же async API, что и VectorStore.

    Позволяет тестировать и тюнить воркеры, семафоры и инференс под железо
    без поднятого сервера PostgreSQL.
    """

    def __init__(self):
        self._lock = asyncio.Lock()
        self._next_id = 1
        self._rows: Dict[int, Dict[str, Any]] = {}
        self._by_item: Dict[str, List[int]] = defaultdict(list)
        self._processed: Dict[str, int] = {}

    async def connect(self, **_kwargs):
        return None

    async def close(self):
        return None

    def start_exact_sync(self, *_a, **_kw):
        return None

    async def exact_sync_once(self, *_a, **_kw) -> int:
        return 0

    async def filter_unprocessed_keys(self, item_keys: Sequence[str]) -> List[str]:
        async with self._lock:
            return [k for k in dict.fromkeys(item_keys) if k not in self._processed and k not in self._by_item]

    async def mark_processed(self, item_key: str, faces: int = 0):
        async with self._lock:
            self._processed[item_key] = int(faces)

    async def upsert_faces_batch(
        self,
        item_key: str,
        faces_data: Sequence[Dict[str, Any]],
        group_key: Optional[str] = None,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    ) -> List[int]:
        if not faces_data:
            return []
        saved = []
        files_to_delete = []
        async with self._lock:
            existing_ids = self._by_item[item_key]
            for face in faces_data:
                v = _unit(face["embedding"])
                quality = float(face.get("quality", 0.0))
                crop = face.get("crop_path")
                matched_id = None
                best = -2.0
                for eid in existing_ids:
                    sim = float(np.dot(v, self._rows[eid]["embedding"]))
                    if sim > best:
                        best, matched_id = sim, eid
                if matched_id is not None and 1.0 - best < match_threshold:
                    row = self._rows[matched_id]
                    if quality > row["quality_score"]:
                        if row["crop_path"] and row["crop_path"] != crop:
                            files_to_delete.append(row["crop_path"])
                        row.update(embedding=v, quality_score=quality, crop_path=crop)
                        if matched_id not in saved:
                            saved.append(matched_id)
                    elif crop and crop != row["crop_path"]:
                        files_to_delete.append(crop)
                else:
                    fid = self._next_id
                    self._next_id += 1
                    self._rows[fid] = {
                        "id": fid,
                        "item_key": item_key,
                        "group_key": group_key or item_key,
                        "crop_path": crop,
                        "quality_score": quality,
                        "embedding": v,
                    }
                    existing_ids.append(fid)
                    saved.append(fid)
            self._processed[item_key] = len(existing_ids)
        if files_to_delete:
            await asyncio.to_thread(_remove_files, files_to_delete)
        return saved

    async def search_hnsw(
        self,
        embedding: Sequence[float],
        limit: int = 200,
        max_distance: float = 0.59,
    ) -> List[Dict[str, Any]]:
        q = _unit(embedding)
        min_sim = 1.0 - float(max_distance)
        async with self._lock:
            rows = list(self._rows.values())
        if not rows:
            return []
        mat = np.vstack([r["embedding"] for r in rows])
        sims = mat @ q
        order = np.argsort(-sims)
        hits = []
        for i in order[:limit]:
            if sims[i] < min_sim:
                break
            rec = {k: v for k, v in rows[i].items() if k != "embedding"}
            rec["similarity"] = float(sims[i])
            hits.append(rec)
        return hits

    async def search_exact_pg(
        self,
        embedding: Sequence[float],
        threshold: float = 0.41,
        limit: int = 200,
        timeout: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        rows = await self.search_hnsw(embedding, limit=limit, max_distance=1.0 - float(threshold))
        for r in rows:
            r["match_source"] = "exact"
        return rows

    async def search_parallel(
        self,
        embedding: Sequence[float],
        limit: int = 200,
        exact_threshold: float = 0.41,
        exact_timeout: float = 900.0,
        wait_exact: bool = True,
    ) -> Dict[str, Any]:
        hnsw_rows = await self.search_hnsw(embedding, limit=limit)
        exact_rows = await self.search_exact_pg(embedding, threshold=exact_threshold, limit=limit)
        res = _merge_search(hnsw_rows, None, exact_rows, "in_memory", None, limit)
        if not wait_exact:
            done = asyncio.get_running_loop().create_future()
            done.set_result(res)
            res = dict(res, exact_task=done)
        return res
