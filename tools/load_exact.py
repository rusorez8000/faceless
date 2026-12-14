#tools/load_exact.py
"""
Первичная загрузка векторов из БД в хранилище точного поиска (docs/DEPLOY.md, шаг 9.2).

Запускать, когда сервис exact_search ещё НЕ запущен.

Если лица хранятся в PostgreSQL через pg_store.VectorStore (таблица id + embedding) —
ничего писать не нужно:
    venv/bin/python tools/load_exact.py --store /data/exact --pg-dsn "$PG_DSN" --table face_vectors

Порядок для PostgreSQL: сначала выкатить новый код (он сам ставит новые лица в очередь
<table>_exact_outbox), ПОТОМ запустить эту загрузку. Так ни одно лицо не будет пропущено
(лицо, попавшее и в загрузку, и в очередь, в выдаче окажется один раз).

Для другой БД — написать функцию iterate_db_batches и запустить без --pg-dsn:
    venv/bin/python tools/load_exact.py --store /data/exact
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


def iterate_pg_batches(dsn: str, table: str, batch_size: int = 100_000):
    """(ids, embeddings) из таблицы pg_store.VectorStore порциями по id (без длинной транзакции)."""
    import asyncio

    import asyncpg
    from pgvector.asyncpg import register_vector

    if not table.replace("_", "").isalnum():
        sys.exit(f"Недопустимое имя таблицы: {table!r}")
    loop = asyncio.new_event_loop()
    conn = loop.run_until_complete(asyncpg.connect(dsn=dsn, command_timeout=600))
    loop.run_until_complete(register_vector(conn))
    try:
        last = -1
        while True:
            rows = loop.run_until_complete(conn.fetch(
                f"SELECT id, embedding FROM {table} WHERE id > $1 ORDER BY id LIMIT $2;", last, batch_size))
            if not rows:
                return
            last = int(rows[-1]["id"])
            embs = [r["embedding"].to_numpy() if hasattr(r["embedding"], "to_numpy") else r["embedding"]
                    for r in rows]
            yield [int(r["id"]) for r in rows], embs
    finally:
        loop.run_until_complete(conn.close())
        loop.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default="/data/exact", help="папка хранилища точного поиска")
    ap.add_argument("--pg-dsn", help="читать из PostgreSQL (таблица pg_store.VectorStore)")
    ap.add_argument("--table", default="face_vectors", help="имя таблицы с лицами (с --pg-dsn)")
    args = ap.parse_args()

    store = VectorStore(args.store, dtype="int16", flush_rows=1_000_000)
    if store.count():
        sys.exit(f"В {args.store} уже есть {store.count()} векторов. Для повторной загрузки "
                 f"удалите папку или используйте пустую — иначе будут дубли.")
    total = 0
    source = iterate_pg_batches(args.pg_dsn, args.table) if args.pg_dsn else iterate_db_batches()
    for ids, embs in source:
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
