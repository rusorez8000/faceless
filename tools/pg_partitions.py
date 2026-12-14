#tools/pg_partitions.py
"""
Обслуживание партиционированной таблицы лиц в PostgreSQL + pgvector.

HNSW-индекс по всей базе (100 млн векторов, ~2.6 КБ индекса на вектор) не строится за раз в
оперативной памяти. Поэтому таблица разбивается на партиции, и у каждой свой индекс; этот
инструмент строит их ПО ОДНОЙ — память нужна только на одну партицию.

  status         партиции, строки, есть ли готовый HNSW, его размер; предупреждает, если
                 индекс партиции не поместится в maintenance_work_mem
  build-indexes  строит недостающие HNSW-индексы по одной партиции (CONCURRENTLY — запись не
                 блокируется). Можно прервать и запустить снова: продолжит с недостроенных.
  create-next    заранее создаёт следующие партиции (для таблиц, созданных pg_store:
                 RANGE по id, имена <table>_pNNNNN)

Примеры:
  python tools/pg_partitions.py status        --dsn "$PG_DSN" --table face_vectors
  python tools/pg_partitions.py build-indexes --dsn "$PG_DSN" --table face_vectors --memory 16GB --workers 6
  python tools/pg_partitions.py create-next   --dsn "$PG_DSN" --table face_vectors --rows 5000000

Построение индексов и создание партиций на рабочей базе — только по решению человека
(docs/DEPLOY.md, 7А.5).
"""

import argparse
import asyncio
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

INDEX_BYTES_PER_ROW = 2600     # замер: HNSW m=16, 512 измерений (pgvector 0.6)


def _check_table(name: str) -> str:
    if not name.replace("_", "").isalnum():
        sys.exit(f"Недопустимое имя таблицы: {name!r}")
    return name


async def _connect(dsn):
    import asyncpg
    return await asyncpg.connect(dsn=dsn, command_timeout=None)


async def _leaves(conn, table):
    return await conn.fetch(
        """
        SELECT c.oid::regclass::text AS name, c.relname, c.reltuples::bigint AS rows,
               pg_relation_size(c.oid) AS table_bytes,
               (SELECT ic.relname FROM pg_index x JOIN pg_class ic ON ic.oid = x.indexrelid
                  JOIN pg_am am ON am.oid = ic.relam
                 WHERE x.indrelid = c.oid AND am.amname = 'hnsw' AND x.indisvalid AND x.indisready
                 LIMIT 1) AS hnsw_index,
               (SELECT pg_relation_size(x.indexrelid) FROM pg_index x JOIN pg_class ic ON ic.oid = x.indexrelid
                  JOIN pg_am am ON am.oid = ic.relam
                 WHERE x.indrelid = c.oid AND am.amname = 'hnsw' AND x.indisvalid LIMIT 1) AS index_bytes,
               (SELECT array_agg(ic.relname) FROM pg_index x JOIN pg_class ic ON ic.oid = x.indexrelid
                  JOIN pg_am am ON am.oid = ic.relam
                 WHERE x.indrelid = c.oid AND am.amname = 'hnsw' AND NOT x.indisvalid) AS invalid_indexes
        FROM pg_partition_tree($1::regclass) t JOIN pg_class c ON c.oid = t.relid
        WHERE t.isleaf ORDER BY 1;
        """,
        table,
    )


def _gb(b):
    return f"{(b or 0) / 2**30:7.2f} ГБ"


def _parse_size(text: str) -> int:
    text = text.strip().upper().replace(" ", "")
    for suffix, mul in (("TB", 2**40), ("GB", 2**30), ("MB", 2**20), ("KB", 2**10), ("B", 1)):
        if text.endswith(suffix):
            return int(float(text[:-len(suffix)]) * mul)
    return int(text)


async def cmd_status(args):
    conn = await _connect(args.dsn)
    try:
        mwm = await conn.fetchval("SHOW maintenance_work_mem")
        rows = await _leaves(conn, args.table)
        mwm_bytes = _parse_size(mwm)
        print(f"Таблица {args.table}: партиций {len(rows)}, maintenance_work_mem = {mwm}")
        print(f"{'партиция':40s} {'строк':>12s} {'таблица':>10s} {'HNSW':>10s}  состояние")
        missing = big = 0
        for r in rows:
            est = max(0, r["rows"]) * INDEX_BYTES_PER_ROW
            state = "готов" if r["hnsw_index"] else "НЕТ ИНДЕКСА"
            if r["invalid_indexes"]:
                state += f" (недостроенный: {', '.join(r['invalid_indexes'])})"
            if not r["hnsw_index"]:
                missing += 1
                if est > mwm_bytes:
                    big += 1
                    state += f"; оценка индекса {_gb(est).strip()} > maintenance_work_mem"
            print(f"{r['name']:40s} {r['rows']:>12,} {_gb(r['table_bytes'])} {_gb(r['index_bytes'])}  {state}")
        total_idx = sum(r["index_bytes"] or 0 for r in rows)
        print(f"Итого HNSW: {_gb(total_idx).strip()}; партиций без индекса: {missing}")
        if big:
            print(f"⚠️ {big} партиций с индексом больше maintenance_work_mem: строить с --memory побольше "
                  f"или разбить партицию (построение за пределами памяти в разы медленнее).")
    finally:
        await conn.close()


async def _attach_all(conn, parent_idx: str, table: str) -> int:
    """Присоединить готовые HNSW-индексы партиций к индексу родителя (если ещё не)."""
    rows = await conn.fetch(
        """
        SELECT ic.oid::regclass::text AS idx
        FROM pg_partition_tree($1::regclass) t
        JOIN pg_index x ON x.indrelid = t.relid
        JOIN pg_class ic ON ic.oid = x.indexrelid
        JOIN pg_am am ON am.oid = ic.relam
        WHERE t.isleaf AND am.amname = 'hnsw' AND x.indisvalid
          AND NOT EXISTS (SELECT 1 FROM pg_inherits i WHERE i.inhrelid = x.indexrelid);
        """,
        table,
    )
    for r in rows:
        await conn.execute(f"ALTER INDEX {parent_idx} ATTACH PARTITION {r['idx']};")
    return len(rows)


async def cmd_build(args):
    if not re.fullmatch(r"\d+(\.\d+)?\s*(kB|MB|GB|TB)?", args.memory):
        sys.exit(f"--memory: ожидается вида 8GB или 512MB, получено {args.memory!r}")
    conn = await _connect(args.dsn)
    t = args.table
    try:
        parent_idx = None
        if args.parent_index:
            # индекс на родителе ON ONLY: новые партиции будут получать индекс автоматически;
            # становится валидным, когда к нему присоединены индексы всех партиций
            parent_idx = f"idx_{t}_hnsw"
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS {parent_idx} ON ONLY {t} USING hnsw "
                f"(embedding vector_cosine_ops) WITH (m = {args.m}, ef_construction = {args.ef_construction});")
        todo = [r for r in await _leaves(conn, t) if not r["hnsw_index"]]
        if not todo:
            print("Все партиции уже с HNSW-индексом.")
        for n, r in enumerate(todo, 1):
            for bad in r["invalid_indexes"] or []:       # остатки прерванного CONCURRENTLY
                print(f"  удаляю недостроенный индекс {bad}")
                if not args.dry_run:
                    await conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {bad};")
            idx = f"{r['relname']}_hnsw"
            est = max(0, r["rows"]) * INDEX_BYTES_PER_ROW
            print(f"[{n}/{len(todo)}] {r['name']}: ~{r['rows']:,} строк, оценка индекса {_gb(est).strip()}", flush=True)
            if args.dry_run:
                continue
            t0 = time.perf_counter()
            await conn.execute(f"SET maintenance_work_mem = '{args.memory}';")
            await conn.execute(f"SET max_parallel_maintenance_workers = {int(args.workers)};")
            await conn.execute(
                f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {idx} ON {r['name']} USING hnsw "
                f"(embedding vector_cosine_ops) WITH (m = {args.m}, ef_construction = {args.ef_construction});")
            print(f"    готово за {time.perf_counter() - t0:.0f} с", flush=True)
        if parent_idx and not args.dry_run:
            n = await _attach_all(conn, parent_idx, t)
            if n:
                print(f"Присоединено к {parent_idx}: {n} индекс(ов) партиций")
        if not args.dry_run:
            left = [r["name"] for r in await _leaves(conn, t) if not r["hnsw_index"]]
            print("ГОТОВО: у всех партиций есть HNSW-индекс." if not left
                  else f"Остались без индекса: {', '.join(left)}")
            if left:
                sys.exit(2)
    finally:
        await conn.close()


async def cmd_create_next(args):
    os.environ.setdefault("FACE_EXACT_ENABLED", "0")
    from pg_store import VectorStore
    store = VectorStore(dsn=args.dsn, table_name=args.table, partition_rows=args.rows, exact_enabled=False)
    await store.connect(ensure_schema=False, exact_sync=False)
    try:
        if not store._managed_partitions:
            sys.exit("Таблица не разбита на партиции схемой pg_store (RANGE по id, имена <table>_pNNNNN) — "
                     "создавайте партиции своим способом.")
        n = await store.ensure_partitions(spare=args.spare)
        print(f"Создано партиций: {n}")
    finally:
        await store.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--dsn", default=os.environ.get("PG_DSN"), required=os.environ.get("PG_DSN") is None)
        p.add_argument("--table", default="face_vectors")

    a = sub.add_parser("status", help="состояние партиций и индексов")
    common(a)
    b = sub.add_parser("build-indexes", help="построить недостающие HNSW-индексы по одной партиции")
    common(b)
    b.add_argument("--memory", default="8GB", help="maintenance_work_mem на время построения")
    b.add_argument("--workers", type=int, default=6, help="max_parallel_maintenance_workers")
    b.add_argument("--m", type=int, default=16)
    b.add_argument("--ef-construction", type=int, default=64)
    b.add_argument("--no-parent-index", dest="parent_index", action="store_false",
                   help="не создавать индекс на родительской таблице (новые партиции без индекса)")
    b.add_argument("--dry-run", action="store_true", help="только показать, что будет сделано")
    c = sub.add_parser("create-next", help="заранее создать следующие партиции")
    common(c)
    c.add_argument("--rows", type=int, required=True, help="строк в партиции (как при создании таблицы)")
    c.add_argument("--spare", type=int, default=2)

    args = ap.parse_args()
    args.table = _check_table(args.table)
    fn = {"status": cmd_status, "build-indexes": cmd_build, "create-next": cmd_create_next}[args.cmd]
    asyncio.run(fn(args))


if __name__ == "__main__":
    main()
