"""Тесты потокового конвейера worker_pipeline без моделей и без PostgreSQL."""

import asyncio
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pg_store import InMemoryVectorStore  # noqa: E402
from worker_pipeline import IngestPipeline, PhotoItem, crop_prefix  # noqa: E402


class FakeFetcher:
    def __init__(self, delays=None):
        self.delays = delays or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def fetch(self, item):
        await asyncio.sleep(self.delays.get(item.item_key, 0.0))
        return item.source_ref.encode()


class FakePool:
    """Имитирует FaceEnginePool: 'none' — фото без лиц, 'fail' — таймаут, иначе одно лицо."""
    pool_size = 2

    def __init__(self, save_dir):
        self.calls = []
        self.times = {}
        self.save_dir = save_dir

    async def extract_faces_checked(self, img_bytes, save_dir, prefix, timeout=30.0):
        kind = img_bytes.decode()
        self.calls.append(kind)
        self.times[kind] = asyncio.get_running_loop().time()
        await asyncio.sleep(0.01)
        if kind == "fail":
            return None
        if kind == "none":
            return []
        path = os.path.join(save_dir, f"{prefix}_face_0.jpg")
        with open(path, "w") as f:
            f.write(kind)                       # содержимое = чьё это лицо
        v = np.random.default_rng(abs(hash(kind)) % 2**32).normal(size=512)
        return [{"embedding": (v / np.linalg.norm(v)).tolist(), "quality": 1.0, "crop_path": path}]


def test_crop_prefix_unique_and_stable():
    assert crop_prefix("a/1.jpg") == crop_prefix("a/1.jpg")
    assert len({crop_prefix(f"k{i}") for i in range(10_000)}) == 10_000


def test_crops_not_overwritten_and_skip_logic(tmp_path):
    async def main():
        store = InMemoryVectorStore()
        pool = FakePool(str(tmp_path))
        pipe = IngestPipeline(store, FakeFetcher(), pool=pool, save_dir=str(tmp_path), batch_size=3)
        run1 = [PhotoItem(f"A{i}", f"personA{i}") for i in range(5)]
        run2 = [PhotoItem(f"B{i}", f"personB{i}") for i in range(5)] + \
               [PhotoItem("empty", "none"), PhotoItem("broken", "fail")]
        await pipe.run(run1)
        m2 = await pipe.run(run2)
        # кропы первого запуска не перезаписаны вторым
        for row in store._rows.values():
            assert open(row["crop_path"]).read() == "person" + row["item_key"]
        assert len({r["crop_path"] for r in store._rows.values()}) == 10
        assert m2.retry_later == 1
        pool.calls.clear()
        m3 = await pipe.run(run1 + run2)
        # всё обработанное (включая фото без лиц) пропущено; фото с таймаутом — повторено
        assert pool.calls == ["fail"] and m3.skipped_existing == 11
    asyncio.run(main())


def test_streaming_no_batch_barrier(tmp_path):
    """Медленное фото не задерживает остальные: нет ожидания конца пачки."""
    async def main():
        store = InMemoryVectorStore()
        items = [PhotoItem("slow", "p_slow")] + [PhotoItem(f"f{i}", f"p{i}") for i in range(40)]
        pool = FakePool(str(tmp_path))
        pipe = IngestPipeline(store, FakeFetcher({"slow": 1.0}), pool=pool, save_dir=str(tmp_path),
                              batch_size=8, concurrency=8)
        t0 = asyncio.get_running_loop().time()
        m = await pipe.run(items)
        return m, {k: t - t0 for k, t in pool.times.items()}
    m, times = asyncio.run(main())
    assert m.processed == 41
    fast_done = max(t for k, t in times.items() if k != "p_slow")
    # все быстрые фото обработаны, пока медленное ещё скачивается (с барьерами пачек
    # фото из 2-й и следующих пачек ждали бы его ~1 с)
    assert fast_done < 0.9 < times["p_slow"], (fast_done, times["p_slow"])
