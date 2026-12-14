#tools/load_exact.py
"""
Первичная загрузка векторов из БД в хранилище точного поиска (docs/DEPLOY.md, шаг 9.2).

Запускать, когда сервис exact_search ещё НЕ запущен:
    venv/bin/python tools/load_exact.py --store /data/exact

Написать нужно ТОЛЬКО функцию iterate_db_batches под вашу БД. Остальное не менять.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exact_search import VectorStore  # noqa: E402


def iterate_db_batches(batch_size: int = 100_000):
    """ВАШ КОД. Отдавать порциями пары (ids, embeddings):
    * ids — список целых чисел (int64): id лица в вашей БД, уникальный;
    * embeddings — список векторов по 512 чисел (тот же вектор, что лежит в HNSW).
    Читать курсором на стороне сервера, НЕ загружать всю таблицу в память.

    Пример для PostgreSQL + pgvector (psycopg 3: pip install "psycopg[binary]"):

        import psycopg
        with psycopg.connect("postgresql://user:pass@host/db") as conn:
            with conn.cursor(name="exact_export") as cur:
                cur.itersize = batch_size
                cur.execute("SELECT id, embedding::text FROM faces ORDER BY id")
                while rows := cur.fetchmany(batch_size):
                    yield ([r[0] for r in rows],
                           [np.array(r[1].strip("[]").split(","), dtype=np.float32) for r in rows])
    """
    raise NotImplementedError("Напишите iterate_db_batches под вашу БД (см. docstring)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default="/data/exact", help="папка хранилища точного поиска")
    args = ap.parse_args()

    store = VectorStore(args.store, dtype="int16", flush_rows=1_000_000)
    if store.count():
        sys.exit(f"В {args.store} уже есть {store.count()} векторов. Для повторной загрузки "
                 f"удалите папку или используйте пустую — иначе будут дубли.")
    total = 0
    for ids, embs in iterate_db_batches():
        ids = np.asarray(ids, dtype=np.int64)
        embs = np.asarray(embs, dtype=np.float32)
        if embs.ndim != 2 or embs.shape[1] != 512 or len(ids) != len(embs):
            sys.exit(f"Неверная порция: ids {ids.shape}, embeddings {embs.shape} (нужно [N] и [N, 512])")
        total += store.append(ids, embs)
        print(f"загружено {total}", flush=True)
    store.flush()
    print(f"ГОТОВО: {total} векторов в {args.store}")


if __name__ == "__main__":
    main()
