"""
Тесты pg_store.VectorStore на настоящем PostgreSQL + pgvector.

Запускаются, только если задан FACE_TEST_PG_DSN, например:
    FACE_TEST_PG_DSN=postgresql://postgres@/faceless_bench?host=/tmp&port=5432 python -m pytest tests/test_pg_store.py
Каждый тест создаёт и удаляет свою таблицу.
"""

import asyncio
import os
import sys
import time
import uuid

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DSN = os.environ.get("FACE_TEST_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="FACE_TEST_PG_DSN не задан")

if DSN:
    asyncpg = pytest.importorskip("asyncpg")
    pytest.importorskip("pgvector")

import exact_search as ex  # noqa: E402
import pg_store  # noqa: E402

D = 512


def _unit(rng, n=1):
    v = rng.normal(size=(n, D)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _near(v, rng, sim=0.9):
    u = rng.normal(size=D).astype(np.float64)
    u -= u.dot(v) * v
    u /= np.linalg.norm(u)
    out = sim * v + np.sqrt(1 - sim * sim) * u
    return out.astype(np.float32)


async def _store(table, **kw):
    st = pg_store.VectorStore(dsn=DSN, table_name=table, **kw)
    await st.connect(ensure_schema=True, ensure_hnsw=False, exact_sync=False)   # синхронизацию вызывает тест
    return st


async def _drop(st):
    async with st.pool.acquire() as c:
        for t in (st.table, st.items_table, st.outbox_table):
            await c.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
    await st.close()


def _table():
    return "t_" + uuid.uuid4().hex[:12]


def test_upsert_dedup_update_and_processed(tmp_path):
    rng = np.random.default_rng(0)

    async def main():
        st = await _store(_table(), exact_enabled=False)
        try:
            a, b = _unit(rng, 2)
            crops = [tmp_path / f"c{i}.jpg" for i in range(6)]
            for c in crops:
                c.write_bytes(b"x")
            ids = await st.upsert_faces_batch("photo1", [
                {"embedding": a, "quality": 10.0, "crop_path": str(crops[0])},
                {"embedding": b, "quality": 10.0, "crop_path": str(crops[1])}])
            assert len(ids) == 2
            # то же лицо снова, хуже качеством: новой строки нет, новый кроп удалён
            ids2 = await st.upsert_faces_batch("photo1", [
                {"embedding": _near(a, rng, 0.9), "quality": 5.0, "crop_path": str(crops[2])}])
            assert ids2 == [] and not crops[2].exists()
            # лучше качеством: обновление, старый кроп удалён
            ids3 = await st.upsert_faces_batch("photo1", [
                {"embedding": _near(a, rng, 0.9), "quality": 50.0, "crop_path": str(crops[3])}])
            assert ids3 == [ids[0]] and not crops[0].exists() and crops[3].exists()
            # дубль внутри одной партии
            ids4 = await st.upsert_faces_batch("photo2", [
                {"embedding": a, "quality": 1.0, "crop_path": str(crops[4])},
                {"embedding": _near(a, rng, 0.95), "quality": 2.0, "crop_path": str(crops[5])}])
            assert len(ids4) == 1 and not crops[4].exists()
            n = await st.pool.fetchval(f"SELECT count(*) FROM {st.table}")
            assert n == 3
            # фото без лиц отмечается и больше не считается необработанным
            await st.mark_processed("empty_photo", 0)
            todo = await st.filter_unprocessed_keys(["photo1", "empty_photo", "new_photo", "photo2"])
            assert todo == ["new_photo"]
        finally:
            await _drop(st)
    asyncio.run(main())


def test_filter_respects_legacy_rows_without_items_table():
    rng = np.random.default_rng(1)

    async def main():
        st = await _store(_table(), exact_enabled=False)
        try:
            await st.pool.execute(f"INSERT INTO {st.table} (item_key, embedding) VALUES ($1, $2)",
                                  "legacy", _unit(rng)[0])
            assert await st.filter_unprocessed_keys(["legacy", "x"]) == ["x"]
        finally:
            await _drop(st)
    asyncio.run(main())


def test_exact_outbox_survives_service_outage(tmp_path):
    """Векторы, записанные при недоступном exact_search, досылаются после его возврата."""
    from aiohttp.test_utils import TestServer
    rng = np.random.default_rng(2)

    async def main():
        exs = ex.VectorStore(str(tmp_path / "exact"))
        svc = ex.ExactService(exs, ex.ExactSearcher(exs, mode="thread"), flush_seconds=3600)
        server = TestServer(svc.app())
        await server.start_server()
        st = await _store(_table(), exact_enabled=True, exact_url="http://127.0.0.1:9")   # «упавший» сервис
        try:
            vecs = _unit(rng, 5)
            ids = []
            for i, v in enumerate(vecs):
                ids += await st.upsert_faces_batch(f"p{i}", [{"embedding": v, "quality": 1.0, "crop_path": None}])
            with pytest.raises(Exception):
                await st.exact_sync_once()
            assert await st.exact_outbox_size() == 5            # очередь сохранена
            st._exact_url = str(server.make_url("")).rstrip("/")  # сервис «поднялся»
            assert await st.exact_sync_once() == 5
            assert await st.exact_outbox_size() == 0
            hits = ex.ExactSearcher(exs, mode="thread").search(vecs[3], threshold=0.99)[0]
            assert list(hits[0]) == [ids[3]]
            # удаление тоже доходит
            await st.pool.execute(f"INSERT INTO {st.table} (item_key, embedding) VALUES ('p3', $1)", vecs[3])
            assert await st.cleanup_near_duplicates(days=1) == 1
            assert await st.exact_sync_once() == 1
        finally:
            await _drop(st)
            await server.close()
    asyncio.run(main())


def test_hnsw_returns_limit_even_above_ef_search():
    rng = np.random.default_rng(3)

    async def main():
        st = await _store(_table(), exact_enabled=False)
        try:
            vecs = _unit(rng, 1200)
            await st.pool.executemany(f"INSERT INTO {st.table} (item_key, embedding) VALUES ($1, $2)",
                                      [(f"k{i}", v) for i, v in enumerate(vecs)])
            await st._ensure_hnsw()
            st._hnsw_ef_search = 40
            rows = await st.search_hnsw(vecs[0], limit=300, max_distance=2.0)
            assert len(rows) == 300                              # раньше обрезалось до ef_search
            assert rows[0]["similarity"] > 0.999
        finally:
            await _drop(st)
    asyncio.run(main())


def test_hnsw_not_auto_built_on_big_table(monkeypatch):
    rng = np.random.default_rng(4)

    async def main():
        st = await _store(_table(), exact_enabled=False)
        try:
            await st.pool.executemany(f"INSERT INTO {st.table} (item_key, embedding) VALUES ($1, $2)",
                                      [(f"k{i}", v) for i, v in enumerate(_unit(rng, 50))])
            await st.pool.execute(f"ANALYZE {st.table}")
            monkeypatch.setattr(pg_store, "HNSW_AUTO_BUILD_MAX_ROWS", 10)
            await st._ensure_hnsw()
            has = await st.pool.fetchval("SELECT count(*) FROM pg_indexes WHERE tablename=$1 "
                                         "AND indexdef ILIKE '%hnsw%'", st.table)
            assert has == 0
            storage = await st.pool.fetchval("SELECT attstorage FROM pg_attribute WHERE attrelid=$1::regclass "
                                             "AND attname='embedding'", st.table)
            assert storage in ("p", b"p")                        # новая таблица — STORAGE PLAIN
        finally:
            await _drop(st)
    asyncio.run(main())


def test_search_parallel_two_phase(tmp_path):
    from aiohttp.test_utils import TestServer
    rng = np.random.default_rng(5)

    async def main():
        exs = ex.VectorStore(str(tmp_path / "exact2"))
        svc = ex.ExactService(exs, ex.ExactSearcher(exs, mode="thread"), flush_seconds=3600)
        server = TestServer(svc.app())
        await server.start_server()
        st = await _store(_table(), exact_enabled=True, exact_url=str(server.make_url("")).rstrip("/"))
        try:
            vecs = _unit(rng, 200)
            for i in range(0, 200, 20):
                for j in range(i, i + 20):
                    await st.upsert_faces_batch(f"p{j}", [{"embedding": vecs[j], "quality": 1.0}])
            while await st.exact_sync_once():
                pass
            await st._ensure_hnsw()
            t0 = time.monotonic()
            res = await st.search_parallel(vecs[7], limit=10, exact_threshold=0.5, wait_exact=False)
            assert res["exact_pending"] and res["results"][0]["match_source"] == "hnsw"
            full = await res["exact_task"]
            assert full["results"][0]["match_source"] == "both" and full["exact_backend"] == "service"
            assert time.monotonic() - t0 < 30
        finally:
            await _drop(st)
            await server.close()
    asyncio.run(main())


# ============================================================================ партиции
def test_partitioned_table_auto_partitions_and_fanout_search():
    rng = np.random.default_rng(10)

    async def main():
        table = _table()
        st = pg_store.VectorStore(dsn=DSN, table_name=table, exact_enabled=False, partition_rows=50)
        await st.connect(ensure_schema=True, exact_sync=False)
        try:
            assert st._partitioned and st._managed_partitions
            assert len(await st.leaf_partitions(max_age=0)) == 3          # текущая + 2 запасные
            vecs = _unit(rng, 400)
            ids = []
            for p in range(100):                                          # 400 строк >> 150 мест
                ids += await st.upsert_faces_batch(
                    f"photo{p}", [{"embedding": vecs[4 * p + i], "quality": 1.0} for i in range(4)])
            assert len(ids) == 400
            assert await st.pool.fetchval(f"SELECT count(*) FROM {table}") == 400
            leaves = await st.leaf_partitions(max_age=0)
            assert len(leaves) >= 8 and all(x["has_hnsw"] for x in leaves)
            res = await st.search_parallel(vecs[311], limit=5, wait_exact=True)
            assert res["results"][0]["id"] == ids[311] and res["results"][0]["similarity"] > 0.999
            assert res["hnsw_partitions"] == len(leaves) and res["hnsw_partitions_skipped"] == []
        finally:
            await _drop(st)
    asyncio.run(main())


def test_unindexed_partition_skipped_then_built_by_tool():
    import subprocess
    rng = np.random.default_rng(11)

    async def main():
        table = _table()
        conn = await asyncpg.connect(DSN)
        from pgvector.asyncpg import register_vector
        await register_vector(conn)
        await conn.execute(f"""CREATE TABLE {table} (id BIGSERIAL NOT NULL, item_key TEXT NOT NULL, group_key TEXT,
            crop_path TEXT, quality_score REAL DEFAULT 0, embedding vector(512) NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW(), PRIMARY KEY (id)) PARTITION BY RANGE (id)""")
        await conn.execute(f"CREATE TABLE {table}_a PARTITION OF {table} FOR VALUES FROM (1) TO (101)")
        await conn.execute(f"CREATE TABLE {table}_b PARTITION OF {table} FOR VALUES FROM (101) TO (201)")
        vecs = _unit(rng, 200)
        await conn.executemany(f"INSERT INTO {table} (item_key, embedding) VALUES ($1, $2)",
                               [(f"k{i}", v) for i, v in enumerate(vecs)])
        await conn.execute(f"CREATE INDEX ON {table}_a USING hnsw (embedding vector_cosine_ops)")
        await conn.execute(f"ANALYZE {table}")
        await conn.close()
        st = pg_store.VectorStore(dsn=DSN, table_name=table, exact_enabled=False, partition_rows=0)
        await st.connect(exact_sync=False)
        try:
            res = await st.search_parallel(vecs[150], limit=3)            # строка из партиции _b
            assert res["hnsw_partitions_skipped"] == [f"{table}_b"]
            assert all(r["id"] != 151 for r in res["results"])
            tool = [sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                 "tools", "pg_partitions.py")]
            out = subprocess.run(tool + ["build-indexes", "--dsn", DSN, "--table", table, "--memory", "256MB",
                                         "--workers", "0"], capture_output=True, text=True)
            assert out.returncode == 0, out.stdout + out.stderr
            assert "ГОТОВО" in out.stdout
            status = subprocess.run(tool + ["status", "--dsn", DSN, "--table", table], capture_output=True, text=True)
            assert status.returncode == 0 and "партиций без индекса: 0" in status.stdout, status.stdout
            st._leaves = None
            res = await st.search_parallel(vecs[150], limit=3)
            assert res["hnsw_partitions_skipped"] == [] and res["results"][0]["id"] == 151
            # родительский индекс валиден: новые партиции получат индекс автоматически
            valid = await st.pool.fetchval("SELECT x.indisvalid FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid "
                                           "WHERE c.relname = $1", f"idx_{table}_hnsw")
            assert valid is True
        finally:
            await _drop(st)
    asyncio.run(main())
