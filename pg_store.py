# pg_store.py
"""
Абстрактный слой хранения и поиска эмбеддингов в PostgreSQL + pgvector.

Содержит только базовую логику производительности, конкурентности и математики
(без привязки к предметной области и внешним источникам):
  * раздельные пулы соединений (`pool` для массовой записи воркеров и
    `search_pool` для интерактивного поиска);
  * транзакционные `SET LOCAL hnsw.ef_search` / `enable_seqscan` без утечки
    настроек в пул соединений;
  * пакетная вставка/дедупликация с `pg_advisory_xact_lock` по хешу ключа;
  * параллельный поиск (HNSW + демон `exact_search.py` с автоматическим
    фолбэком на точный перебор в PostgreSQL без HNSW);
  * circuit breaker + неблокирующая фоновая синхронизация с `exact_search.py`;
  * графовая кластеризация совпадений по `group_key` через `face_math` и `MATH_POOL`;
  * `InMemoryVectorStore` — легковесная заглушка с тем же async API для
    бенчмарков пайплайна и воркеров без поднятого PostgreSQL.
"""

import asyncio
import hashlib
import logging
import os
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

DEFAULT_MATCH_THRESHOLD = 0.4


def advisory_lock_key(item_key: str) -> int:
    """Детерминированный 60-битный ключ для pg_advisory_xact_lock."""
    return int(hashlib.md5(item_key.encode("utf-8")).hexdigest()[:15], 16)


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
        self._bg_sync_tasks = set()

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

    def _schedule_exact_sync(self, coro):
        """Неблокирующая фоновая синхронизация с exact_search (не тормозит воркеры)."""
        if not self._exact_enabled or self._is_exact_circuit_open() or len(self._bg_sync_tasks) >= 64:
            coro.close()
            return
        task = asyncio.create_task(coro)
        self._bg_sync_tasks.add(task)
        task.add_done_callback(self._bg_sync_tasks.discard)

    async def connect(self, ensure_schema: bool = True, ensure_hnsw: bool = True):
        """Создаёт раздельные пулы соединений (pool + search_pool) и при необходимости схему."""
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
                    await boot.execute("CREATE EXTENSION IF NOT EXISTS vector;")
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
            except Exception as e:
                logger.error("❌ [VectorStore] Ошибка подключения (%s): %s (попытка %d/%d)",
                             type(e).__name__, e, attempt, retries)
                if attempt == retries:
                    raise
                await asyncio.sleep(3)

        if ensure_schema:
            async with self.pool.acquire() as conn:
                await conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self.table} (
                        id BIGSERIAL PRIMARY KEY,
                        item_key TEXT NOT NULL,
                        group_key TEXT,
                        crop_path TEXT,
                        quality_score REAL DEFAULT 0.0,
                        embedding vector(512) NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    );
                """)
                await conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{self.table}_item_key ON {self.table} (item_key);"
                )
                await conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{self.table}_group_key ON {self.table} (group_key);"
                )
                if ensure_hnsw:
                    await conn.execute(
                        f"CREATE INDEX IF NOT EXISTS idx_{self.table}_hnsw "
                        f"ON {self.table} USING hnsw (embedding vector_cosine_ops) "
                        f"WITH (m = 16, ef_construction = 64);"
                    )

    async def close(self):
        if self._bg_sync_tasks:
            tasks = list(self._bg_sync_tasks)
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._bg_sync_tasks.clear()
        if self._exact_session is not None and not self._exact_session.closed:
            await self._exact_session.close()
            self._exact_session = None
        if self.search_pool is not None:
            await self.search_pool.close()
            self.search_pool = None
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    # --- Синхронизация с exact_search.py (circuit-broken) --------------------

    async def sync_exact_append(self, ids: Sequence[int], embeddings: Sequence[Sequence[float]]):
        if not self._exact_enabled or not ids or self._is_exact_circuit_open():
            return
        try:
            from exact_search import exact_append
            session = self._get_exact_session()
            await asyncio.wait_for(
                exact_append(session, list(ids), list(embeddings), url=self._exact_url),
                timeout=3.0,
            )
            self._reset_exact_circuit()
        except Exception as e:
            self._trip_exact_circuit()
            logger.debug("⚠️ [ExactSearch] sync_exact_append пропущен (%s: %s) — пауза %ds",
                         type(e).__name__, e, int(self._exact_backoff_sec))

    async def sync_exact_delete(self, ids: Sequence[int]):
        if not self._exact_enabled or not ids or self._is_exact_circuit_open():
            return
        try:
            from exact_search import exact_delete
            session = self._get_exact_session()
            await asyncio.wait_for(
                exact_delete(session, list(ids), url=self._exact_url),
                timeout=3.0,
            )
            self._reset_exact_circuit()
        except Exception as e:
            self._trip_exact_circuit()
            logger.debug("⚠️ [ExactSearch] sync_exact_delete пропущен (%s: %s) — пауза %ds",
                         type(e).__name__, e, int(self._exact_backoff_sec))

    # --- Ингест и дедупликация -----------------------------------------------

    async def filter_unprocessed_keys(self, item_keys: Sequence[str]) -> List[str]:
        """Отсеивает уже обработанные item_key одним батч-запросом до скачивания/инференса."""
        if not item_keys:
            return []
        unique_keys = list(dict.fromkeys(item_keys))
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT DISTINCT item_key FROM {self.table} WHERE item_key = ANY($1::text[]);",
                unique_keys,
            )
        existing = {r["item_key"] for r in rows}
        return [k for k in unique_keys if k not in existing]

    async def upsert_faces_batch(
        self,
        item_key: str,
        faces_data: Sequence[Dict[str, Any]],
        group_key: Optional[str] = None,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    ) -> List[int]:
        """Пакетное сохранение лиц одного изображения в одной транзакции с advisory lock.

        Защищает от гонок и дубликатов:
          * `pg_advisory_xact_lock` сериализует параллельные записи с одинаковым `item_key`;
          * если похожее лицо (`embedding <=> $2 < match_threshold`) уже есть в этом `item_key`,
            обновляет вектор и кроп только при более высоком `quality_score`.
        """
        if not faces_data:
            return []

        lock_key = advisory_lock_key(item_key)
        files_to_delete = []
        synced_ids = []
        synced_embs = []

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1);", lock_key)
                for face in faces_data:
                    emb = face["embedding"]
                    quality = float(face.get("quality", 0.0))
                    crop_path = face.get("crop_path")

                    row = await conn.fetchrow(
                        f"""
                        SELECT id, quality_score, crop_path
                        FROM {self.table}
                        WHERE item_key = $1 AND embedding <=> $2 < $3
                        ORDER BY embedding <=> $2 ASC
                        LIMIT 1;
                        """,
                        item_key, emb, float(match_threshold),
                    )
                    if row:
                        if quality > float(row["quality_score"] or 0.0):
                            old_crop = row["crop_path"]
                            if old_crop and old_crop != crop_path:
                                files_to_delete.append(old_crop)
                            await conn.execute(
                                f"""
                                UPDATE {self.table}
                                SET embedding = $1, crop_path = $2, quality_score = $3,
                                    group_key = COALESCE($4, group_key)
                                WHERE id = $5;
                                """,
                                emb, crop_path, quality, group_key, row["id"],
                            )
                            synced_ids.append(int(row["id"]))
                            synced_embs.append(emb)
                        else:
                            if crop_path and crop_path != row["crop_path"]:
                                files_to_delete.append(crop_path)
                    else:
                        new_id = await conn.fetchval(
                            f"""
                            INSERT INTO {self.table}
                                (item_key, group_key, crop_path, quality_score, embedding)
                            VALUES ($1, $2, $3, $4, $5)
                            RETURNING id;
                            """,
                            item_key, group_key or item_key, crop_path, quality, emb,
                        )
                        if new_id is not None:
                            synced_ids.append(int(new_id))
                            synced_embs.append(emb)

        for path in files_to_delete:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

        if synced_ids:
            self._schedule_exact_sync(self.sync_exact_append(synced_ids, synced_embs))

        return synced_ids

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

    async def search_hnsw(
        self,
        embedding: Sequence[float],
        limit: int = 200,
        max_distance: float = 0.59,
    ) -> List[Dict[str, Any]]:
        """Быстрый поиск по HNSW-индексу на выделенном search_pool с SET LOCAL."""
        ef_search = int(self._hnsw_ef_search)
        async with self._get_search_pool().acquire() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL hnsw.ef_search = {ef_search};")
                await conn.execute("SET LOCAL enable_seqscan = off;")
                rows = await conn.fetch(
                    f"""
                    SELECT id, item_key, group_key, crop_path, quality_score, created_at,
                           1 - (embedding <=> $1) AS similarity
                    FROM {self.table}
                    WHERE embedding <=> $1 < $2
                    ORDER BY embedding <=> $1 ASC
                    LIMIT $3;
                    """,
                    embedding, float(max_distance), int(limit),
                )
        return [dict(r) for r in rows]

    async def search_exact_pg(
        self,
        embedding: Sequence[float],
        threshold: float = 0.41,
        limit: int = 200,
        timeout: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Точный перебор без HNSW напрямую в PostgreSQL (enable_indexscan=off, seqscan=on)."""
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
                    embedding, max_dist, int(limit), timeout=eff_timeout,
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
        if self._exact_enabled:
            try:
                from exact_search import exact_search
                session = self._get_exact_session()
                hits = await exact_search(
                    session,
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
            except Exception as e:
                service_err = f"{type(e).__name__}: {e}"
                self._trip_exact_circuit()
                if not self._exact_pg_fallback:
                    raise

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

    async def search_parallel(
        self,
        embedding: Sequence[float],
        limit: int = 200,
        exact_threshold: float = 0.41,
        exact_timeout: float = 900.0,
    ) -> Dict[str, Any]:
        """Параллельно запускает HNSW и точный перебор, объединяет и дедуплицирует по id."""
        hnsw_task = self.search_hnsw(embedding, limit=limit)
        if self._exact_enabled or self._exact_pg_fallback:
            exact_task = self._search_exact_with_backend(
                embedding, threshold=exact_threshold, limit=limit, timeout=exact_timeout
            )
            hnsw_res, exact_res = await asyncio.gather(hnsw_task, exact_task, return_exceptions=True)
        else:
            hnsw_res = await hnsw_task
            exact_res = RuntimeError("FACE_EXACT_ENABLED=0")

        hnsw_error = None
        if isinstance(hnsw_res, Exception):
            hnsw_error = f"{type(hnsw_res).__name__}: {hnsw_res}"
            logger.error("❌ [ParallelSearch] HNSW ошибка: %s", hnsw_error, exc_info=hnsw_res)
            hnsw_rows = []
        else:
            hnsw_rows = list(hnsw_res)

        exact_error = None
        exact_backend = "none"
        if isinstance(exact_res, Exception):
            exact_error = f"{type(exact_res).__name__}: {exact_res}"
            logger.warning("⚠️ [ParallelSearch] Точный поиск недоступен (%s), возвращаем HNSW.", exact_error)
            exact_rows = []
        else:
            exact_rows, exact_backend = exact_res
            exact_rows = list(exact_rows)

        merged: Dict[int, Dict[str, Any]] = {}
        for r in hnsw_rows:
            fid = int(r["id"])
            rec = dict(r)
            rec["match_source"] = "hnsw"
            merged[fid] = rec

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
        }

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
        async with self._get_search_pool().acquire() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL hnsw.ef_search = {max(int(self._hnsw_ef_search), 400)};")
                await conn.execute("SET LOCAL enable_seqscan = off;")
                target_rows = await conn.fetch(
                    f"""
                    SELECT DISTINCT group_key
                    FROM (
                        SELECT group_key, embedding <=> $1 AS dist
                        FROM {self.table}
                        WHERE group_key IS NOT NULL
                        ORDER BY embedding <=> $1 ASC
                        LIMIT $3
                    ) sub
                    WHERE dist <= $2;
                    """,
                    target_embedding, target_distance, int(max_groups),
                )
            group_keys = [r["group_key"] for r in target_rows if r["group_key"]]
            if not group_keys:
                return []

            neighbor_rows = await conn.fetch(
                f"""
                SELECT id, item_key, group_key, crop_path, quality_score, embedding
                FROM {self.table}
                WHERE group_key = ANY($1::text[])
                  AND (embedding <=> $2) > $3;
                """,
                group_keys, target_embedding, target_distance,
            )

        if not neighbor_rows:
            return []

        faces_dicts = []
        for r in neighbor_rows:
            d = dict(r)
            d["embedding"] = np.asarray(d["embedding"], dtype=np.float32)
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

    async def cleanup_near_duplicates(self, days: int = 1, threshold: float = 0.35) -> int:
        """Удаляет почти-дубликаты за последние N дней внутри одинаковых item_key."""
        deleted_total = 0
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT id, item_key, quality_score, crop_path, embedding
                FROM {self.table}
                WHERE created_at >= NOW() - ($1::int * INTERVAL '1 day')
                ORDER BY item_key, quality_score DESC;
                """,
                int(days),
            )
            by_key: Dict[str, List[dict]] = defaultdict(list)
            for r in rows:
                by_key[r["item_key"]].append(dict(r))

            to_delete_ids = []
            to_delete_crops = []
            for key_rows in by_key.values():
                if len(key_rows) < 2:
                    continue
                kept = []
                for r in key_rows:
                    v = np.asarray(r["embedding"], dtype=np.float32)
                    n = float(np.linalg.norm(v))
                    v = v / n if n > 1e-6 else v
                    if any(1.0 - float(np.dot(v, kv)) < threshold for kv in kept):
                        to_delete_ids.append(int(r["id"]))
                        if r.get("crop_path"):
                            to_delete_crops.append(r["crop_path"])
                    else:
                        kept.append(v)

            if to_delete_ids:
                async with conn.transaction():
                    await conn.execute(
                        f"DELETE FROM {self.table} WHERE id = ANY($1::bigint[]);",
                        to_delete_ids,
                    )
                deleted_total = len(to_delete_ids)
                self._schedule_exact_sync(self.sync_exact_delete(to_delete_ids))
                for p in to_delete_crops:
                    if p and os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
        return deleted_total


class InMemoryVectorStore:
    """Абстрактная in-memory заглушка с тем же async API, что и VectorStore.

    Позволяет тестировать и тюнить воркеры, семафоры и инференс под железо
    без поднятого сервера PostgreSQL.
    """

    def __init__(self):
        self._lock = asyncio.Lock()
        self._next_id = 1
        self._rows: Dict[int, Dict[str, Any]] = {}
        self._by_item: Dict[str, List[int]] = defaultdict(list)

    async def connect(self, **_kwargs):
        return None

    async def close(self):
        return None

    async def filter_unprocessed_keys(self, item_keys: Sequence[str]) -> List[str]:
        async with self._lock:
            return [k for k in dict.fromkeys(item_keys) if k not in self._by_item]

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
        async with self._lock:
            existing_ids = self._by_item[item_key]
            for face in faces_data:
                v = np.asarray(face["embedding"], dtype=np.float32)
                norm = float(np.linalg.norm(v))
                if norm > 1e-6:
                    v = v / norm
                quality = float(face.get("quality", 0.0))
                matched_id = None
                for eid in existing_ids:
                    ev = self._rows[eid]["embedding"]
                    if 1.0 - float(np.dot(v, ev)) < match_threshold:
                        matched_id = eid
                        break
                if matched_id is not None:
                    if quality > self._rows[matched_id]["quality_score"]:
                        self._rows[matched_id]["embedding"] = v
                        self._rows[matched_id]["quality_score"] = quality
                        self._rows[matched_id]["crop_path"] = face.get("crop_path")
                        saved.append(matched_id)
                else:
                    fid = self._next_id
                    self._next_id += 1
                    self._rows[fid] = {
                        "id": fid,
                        "item_key": item_key,
                        "group_key": group_key or item_key,
                        "crop_path": face.get("crop_path"),
                        "quality_score": quality,
                        "embedding": v,
                    }
                    existing_ids.append(fid)
                    saved.append(fid)
        return saved

    async def search_hnsw(
        self,
        embedding: Sequence[float],
        limit: int = 200,
        max_distance: float = 0.59,
    ) -> List[Dict[str, Any]]:
        q = np.asarray(embedding, dtype=np.float32)
        n = float(np.linalg.norm(q))
        if n > 1e-6:
            q = q / n
        min_sim = 1.0 - float(max_distance)
        async with self._lock:
            rows = list(self._rows.values())
        hits = []
        for r in rows:
            sim = float(np.dot(q, r["embedding"]))
            if sim >= min_sim:
                rec = {k: v for k, v in r.items() if k != "embedding"}
                rec["similarity"] = sim
                hits.append(rec)
        hits.sort(key=lambda x: x["similarity"], reverse=True)
        return hits[:limit]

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
    ) -> Dict[str, Any]:
        hnsw_rows = await self.search_hnsw(embedding, limit=limit)
        exact_rows = await self.search_exact_pg(embedding, threshold=exact_threshold, limit=limit)
        by_id = {r["id"]: {**r, "match_source": "both"} for r in hnsw_rows}
        exact_only = 0
        for r in exact_rows:
            if r["id"] not in by_id:
                by_id[r["id"]] = {**r, "match_source": "exact"}
                exact_only += 1
        results = sorted(by_id.values(), key=lambda x: x["similarity"], reverse=True)[:limit]
        return {
            "results": results,
            "hnsw_count": len(hnsw_rows),
            "exact_count": len(exact_rows),
            "exact_only_count": exact_only,
            "exact_backend": "in_memory",
            "exact_error": None,
            "hnsw_error": None,
        }
