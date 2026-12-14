#!/usr/bin/env python3
"""
Бенчмарк полного конвейера: воркеры + семафоры + FaceEnginePool + PostgreSQL/InMemory
с одновременной проверкой задержки интерактивного поиска под нагрузкой.

Примеры:
  # 1. Быстрый прогон без PostgreSQL (InMemoryVectorStore + папка с фото):
  python bench_pipeline.py --dir /path/to/photos --limit 200 --probe-mode hnsw

  # 2. Стресс-тест с PostgreSQL + pgvector и параллельным точным поиском:
  PG_DSN=postgresql://user:pass@localhost/faceless_bench \\
    python bench_pipeline.py --dir /path/to/photos --pg --probe-mode parallel --probes 5

  # 3. Синтетический прогон (без фото и без БД):
  python bench_pipeline.py --synthetic 100
"""

import argparse
import asyncio
import json
import os
import sys

import numpy as np

import face_config as cfg
from core import FaceEnginePool
from pg_store import InMemoryVectorStore, VectorStore
from worker_pipeline import (
    IngestPipeline,
    LocalDirFetcher,
    PhotoItem,
    SyntheticFetcher,
    run_concurrent_search_probe,
)


async def _run(args):
    pool = FaceEnginePool(pool_size=args.workers or cfg.WORKERS, intra_threads=args.intra_threads)
    await pool.start()

    if args.pg:
        store = VectorStore(dsn=args.pg_dsn, table_name=args.table)
        await store.connect(ensure_schema=True, ensure_hnsw=True)
    else:
        store = InMemoryVectorStore()

    try:
        if args.dir:
            items = LocalDirFetcher.scan_dir(args.dir, limit=args.limit)
            fetcher = LocalDirFetcher()
        else:
            n = args.synthetic or 50
            items = [PhotoItem(item_key=f"syn_{i}", source_ref=f"syn_{i}", group_key=f"g_{i // 5}") for i in range(n)]
            fetcher = SyntheticFetcher()

        face_sem = asyncio.Semaphore(args.face_sem or max(1, pool.pool_size * 2))
        pipeline = IngestPipeline(
            store,
            fetcher,
            pool=pool,
            save_dir=args.crops_dir,
            face_sem=face_sem,
            batch_size=args.batch_size,
            skip_existing=not args.no_skip,
        )

        rng = np.random.default_rng(123)
        q_vec = rng.normal(size=512).astype(np.float32)
        q_vec /= np.linalg.norm(q_vec)

        ingest_task = asyncio.create_task(pipeline.run(items))
        probe_task = None
        if args.probes > 0:
            probe_task = asyncio.create_task(
                run_concurrent_search_probe(
                    store,
                    q_vec.tolist(),
                    query_image_path=args.probe_photo,
                    pool=pool,
                    mode=args.probe_mode,
                    count=args.probes,
                    interval_sec=args.probe_interval,
                )
            )

        metrics = await ingest_task
        probe_res = await probe_task if probe_task else None

        report = {
            "config": {
                "physical_cores": cfg.PHYSICAL_CORES,
                "logical_cpus": cfg.LOGICAL_CPUS,
                "workers": pool.pool_size,
                "intra_threads": pool.intra_threads,
                "face_sem": args.face_sem or max(1, pool.pool_size * 2),
                "hnsw_ef_search": cfg.HNSW_EF_SEARCH,
                "backend": "postgresql" if args.pg else "in_memory",
            },
            "ingest": metrics.summary(),
            "search_under_load": probe_res,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        await store.close()
        await pool.close()


def main():
    p = argparse.ArgumentParser(description="Бенчмарк конвейера faceless под железо")
    p.add_argument("--dir", help="Папка с тестовыми фото")
    p.add_argument("--limit", type=int, default=0, help="Максимум фото из --dir")
    p.add_argument("--synthetic", type=int, default=0, help="Число синтетических JPEG (если не указан --dir)")
    p.add_argument("--workers", type=int, default=0, help="Число воркеров FaceEnginePool")
    p.add_argument("--intra-threads", type=int, default=cfg.INTRA_THREADS)
    p.add_argument("--face-sem", type=int, default=0, help="Размер FACE_SEM")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--crops-dir", default="database_crops_bench")
    p.add_argument("--no-skip", action="store_true", help="Не пропускать уже записанные item_key")
    p.add_argument("--pg", action="store_true", help="Использовать PostgreSQL + pgvector (PG_DSN / DB_*)")
    p.add_argument("--pg-dsn", default=os.getenv("PG_DSN"))
    p.add_argument("--table", default="face_vectors_bench")
    p.add_argument("--probes", type=int, default=3, help="Число поисковых проб во время работы воркеров")
    p.add_argument("--probe-mode", choices=["hnsw", "parallel", "exact_pg"], default="hnsw")
    p.add_argument("--probe-interval", type=float, default=0.5)
    p.add_argument("--probe-photo", default=None, help="Путь к тестовому эталонному фото для поиска")
    args = p.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
