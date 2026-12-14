"""Тесты точного поиска: полнота (ничего не пропущено) против эталонного перебора в fp32."""

import asyncio
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import exact_search as ex  # noqa: E402

D = 512


def _unit(rng, n):
    v = rng.normal(size=(n, D)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _planted(rng, q, sims):
    """Векторы с заданным ИСТИННЫМ сходством к q (в fp32)."""
    out = []
    for t in sims:
        u = rng.normal(size=D).astype(np.float64)
        u -= u.dot(q) * q
        u /= np.linalg.norm(u)
        out.append(t * q + np.sqrt(1 - t * t) * u)
    return np.asarray(out, np.float32)


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(0)
    queries = _unit(rng, 5).astype(np.float64)
    base = _unit(rng, 60_000)
    # пограничные векторы: истинное сходство вокруг порога 0.28 и высокие совпадения
    planted = np.vstack([_planted(rng, q, np.concatenate([np.linspace(0.2795, 0.2805, 21),
                                                          [0.35, 0.5, 0.8, 0.95]])) for q in queries])
    vecs = np.vstack([base, planted])
    ids = np.arange(len(vecs), dtype=np.int64) * 7 + 3          # id не совпадают с номерами строк
    perm = rng.permutation(len(vecs))
    return queries.astype(np.float32), ids[perm], vecs[perm], tmp_path


def _truth(queries, vecs):
    vn = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    return queries.astype(np.float64) @ vn.astype(np.float64).T


@pytest.mark.parametrize("dtype,mode", [("int16", "process"), ("int16", "thread"), ("float32", "thread")])
def test_threshold_search_misses_nothing(data, dtype, mode):
    queries, ids, vecs, tmp = data
    store = ex.VectorStore(str(tmp / dtype), dtype=dtype, flush_rows=10_000)
    store.append(ids[:40_000], vecs[:40_000])
    store.flush()
    store.append(ids[40_000:], vecs[40_000:])        # часть остаётся в несброшенном буфере
    searcher = ex.ExactSearcher(store, threads=3, chunk_rows=7_000, mode=mode)
    res = searcher.search(queries, threshold=0.28)
    searcher.close()
    truth = _truth(queries, vecs)
    for j, (rid, rsim) in enumerate(res):
        true_ids = set(ids[truth[j] >= 0.28])
        assert true_ids <= set(rid), "пропущен сосед с истинным сходством ≥ порога"
        extra = set(rid) - true_ids
        by_id = dict(zip(ids, truth[j]))
        assert all(by_id[i] >= 0.28 - store.margin for i in extra)   # лишнее — только в пределах погрешности
        err = np.abs(rsim - np.array([by_id[i] for i in rid]))
        assert err.max() <= store.margin / 2, err.max()               # сходства точны до ±margin/2
        assert np.all(np.diff(rsim) <= 0)


def test_int16_error_bound_holds(tmp_path):
    rng = np.random.default_rng(1)
    v = _unit(rng, 200_000)
    q = _unit(rng, 8)
    exact = q.astype(np.float64) @ v.astype(np.float64).T
    enc = ex.VectorStore(str(tmp_path / "b"))._encode(v)
    approx = (q / ex.I16_SCALE) @ enc.astype(np.float32).T
    bound = np.sqrt(D) * 0.5 / ex.I16_SCALE + 3e-5           # доказуемая граница ≈ 3.8e-4
    assert np.abs(exact - approx).max() < bound < ex.MARGIN_I16 / 2


def test_topk_contains_true_topk_and_mixed_modes_in_one_pass(data):
    queries, ids, vecs, tmp = data
    store = ex.VectorStore(str(tmp / "k"), flush_rows=25_000)
    store.append(ids, vecs)
    store.flush()
    s = ex.ExactSearcher(store, threads=2, chunk_rows=9_000, mode="thread")
    res = s.search(queries, threshold=[0.28, None, 0.5, None, 0.28], top_k=[None, 10, None, 3, 2])
    truth = _truth(queries, vecs)
    # запрос 0: только порог — не обрезан соседними top-k запросами
    assert set(ids[truth[0] >= 0.28]) <= set(res[0][0])
    for j, k in ((1, 10), (3, 3)):
        true_top = set(ids[np.argsort(-truth[j])[:k]])
        assert true_top <= set(res[j][0])
    # порог + top_k: не больше k (+ равные k-му в пределах погрешности), все ≥ порога
    assert set(ids[np.argsort(-truth[4])[:2]]) <= set(res[4][0])
    assert np.all(res[4][1] >= 0.28 - store.margin)


def test_delete_and_compact_preserve_results(data):
    queries, ids, vecs, tmp = data
    store = ex.VectorStore(str(tmp / "c"), flush_rows=5_000)
    for s0 in range(0, len(ids), 5_000):
        store.append(ids[s0:s0 + 5_000], vecs[s0:s0 + 5_000])
    store.flush()
    searcher = ex.ExactSearcher(store, threads=2, mode="thread")
    before = searcher.search(queries, threshold=0.28)
    victim = int(before[0][0][0])
    store.delete([victim])
    assert store.compact(target_rows=20_000) > 0
    assert len(store.segments()) < 13
    after = searcher.search(queries, threshold=0.28)
    assert victim not in set(after[0][0])
    assert set(before[1][0]) == set(after[1][0])
    assert store.count() == len(ids)


def test_resent_ids_appear_once(tmp_path):
    rng = np.random.default_rng(3)
    v = _unit(rng, 1_000)
    store = ex.VectorStore(str(tmp_path / "d"))
    store.append(np.arange(1_000), v)
    store.flush()
    store.append([5, 5], v[[5, 5]])                           # повторная отправка после сбоя
    ids, sims = ex.ExactSearcher(store, mode="thread").search(v[5], threshold=0.9)[0]
    assert list(ids) == [5]


def test_append_validation(tmp_path):
    store = ex.VectorStore(str(tmp_path / "v"))
    with pytest.raises(ValueError):
        store.append([1], np.ones((1, 10)))
    bad = np.ones((3, D), np.float32)
    bad[1] = np.nan
    bad[2] = 0
    assert store.append([1, 2, 3], bad) == 1                  # NaN и нулевой вектор отброшены
    reopened = ex.VectorStore(str(tmp_path / "v"), dtype="float32")
    assert reopened.dtype == np.int16                         # тип хранилища фиксирован в meta.json


def test_service_roundtrip(tmp_path):
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    rng = np.random.default_rng(2)
    vecs = _unit(rng, 3_000)
    q = vecs[17]

    async def main():
        store = ex.VectorStore(str(tmp_path / "svc"))
        svc = ex.ExactService(store, ex.ExactSearcher(store, threads=2), flush_seconds=3600)   # процессы, как в проде
        async with TestClient(TestServer(svc.app())) as client:
            r = await client.post("/append", json={"ids": list(range(3_000)), "embeddings": vecs.tolist()})
            assert (await r.json())["appended"] == 3_000
            reqs = [client.post("/search", json={"embedding": q.tolist(), "threshold": 0.9}),
                    client.post("/search", json={"embedding": q.tolist(), "threshold": None, "top_k": 5})]
            a, b = [await x.json() for x in await asyncio.gather(*reqs)]
            assert a["results"][0][0]["id"] == 17 and len(a["results"][0]) == 1
            assert len(b["results"][0]) >= 5 and b["results"][0][0]["id"] == 17
            await client.post("/delete", json={"ids": [17]})
            c = await (await client.post("/search", json={"embedding": q.tolist(), "threshold": 0.9})).json()
            assert c["results"][0] == []
            assert (await (await client.post("/compact")).json())["merged_segments"] >= 0
            st = await (await client.get("/stats")).json()
            assert st["vectors"] == 3_000
    asyncio.run(main())
