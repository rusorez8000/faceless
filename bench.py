#bench.py
"""
Подбор конфигурации пула под конкретный сервер.

    python bench.py --dir /path/to/photos --configs 8x1,12x1,16x1,4x2 --repeat 2

Каждая конфигурация WORKERSxINTRA_THREADS запускается в отдельном процессе
(параметры читаются из окружения при импорте). Выводит фото/с, лица/с и
задержки p50/p95. Победителя задайте через FACE_WORKERS / FACE_INTRA_THREADS.

Перед замером на VDS проверьте steal time: `vmstat 1` (колонка st) —
на выделенном сервере с i9-9900K она должна быть 0.
"""

import argparse
import asyncio
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _load_images(directory: str, limit: int) -> list:
    files = sorted(f for f in glob.glob(os.path.join(directory, "**", "*"), recursive=True)
                   if f.lower().endswith(IMAGE_EXT))[:limit]
    if not files:
        raise SystemExit(f"В {directory} нет изображений")
    out = []
    for f in files:
        with open(f, "rb") as fh:
            out.append((os.path.basename(f), fh.read()))
    return out


async def _bench_worker(args) -> dict:
    import core
    images = _load_images(args.dir, args.limit)
    pool = core.FaceEnginePool()
    t0 = time.perf_counter()
    await pool.start()
    init_s = time.perf_counter() - t0
    save_dir = tempfile.mkdtemp(prefix="facebench_")
    try:
        # прогрев: по одному фото на воркер
        await asyncio.gather(*(pool.extract_faces(d, save_dir, f"w{i}")
                               for i, (_, d) in enumerate(images[:pool.pool_size])))
        latencies, faces = [], 0

        async def one(i, data):
            nonlocal faces
            t = time.perf_counter()
            res = await pool.extract_faces(data, save_dir, f"b{i}", timeout=120)
            latencies.append(time.perf_counter() - t)
            faces += len(res)

        jobs = [(i, d) for r in range(args.repeat) for i, (_, d) in enumerate(images)]
        t0 = time.perf_counter()
        await asyncio.gather(*(one(i, d) for i, d in jobs))
        wall = time.perf_counter() - t0
    finally:
        await pool.close()
        shutil.rmtree(save_dir, ignore_errors=True)
    latencies.sort()
    return {
        "workers": pool.pool_size, "intra": pool.intra_threads, "init_s": round(init_s, 2),
        "images": len(jobs), "faces": faces, "wall_s": round(wall, 3),
        "img_per_s": round(len(jobs) / wall, 2), "faces_per_s": round(faces / wall, 2),
        "p50_ms": round(statistics.median(latencies) * 1000, 1),
        "p95_ms": round(latencies[int(0.95 * (len(latencies) - 1))] * 1000, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="папка с тестовыми фото (типичными для вашей нагрузки)")
    ap.add_argument("--configs", default="", help="список WORKERSxTHREADS через запятую, напр. 8x1,16x1,4x2")
    ap.add_argument("--limit", type=int, default=200, help="максимум фото из папки")
    ap.add_argument("--repeat", type=int, default=1, help="сколько раз прогнать набор")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        print(json.dumps(asyncio.run(_bench_worker(args))))
        return

    import face_config as cfg
    configs = args.configs or (f"{cfg.PHYSICAL_CORES}x1,{cfg.LOGICAL_CPUS}x1,"
                               f"{max(1, cfg.PHYSICAL_CORES // 2)}x2")
    print(f"CPU: {cfg.PHYSICAL_CORES} физ. ядер / {cfg.LOGICAL_CPUS} логич.")
    print(f"{'config':>8} {'img/s':>8} {'faces/s':>8} {'p50 ms':>8} {'p95 ms':>8} {'init s':>7}")
    for conf in [c.strip() for c in configs.split(",") if c.strip()]:
        workers, threads = conf.lower().split("x")
        env = dict(os.environ, FACE_WORKERS=workers, FACE_INTRA_THREADS=threads)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--dir", args.dir,
               "--limit", str(args.limit), "--repeat", str(args.repeat)]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__)))
        if proc.returncode != 0:
            print(f"{conf:>8} ОШИБКА:\n{proc.stderr[-2000:]}")
            continue
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        print(f"{conf:>8} {r['img_per_s']:>8} {r['faces_per_s']:>8} {r['p50_ms']:>8} "
              f"{r['p95_ms']:>8} {r['init_s']:>7}")


if __name__ == "__main__":
    main()
