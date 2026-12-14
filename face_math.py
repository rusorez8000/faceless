#face_math.py
"""
Векторная математика по эмбеддингам: кластеризация и пересечение кластеров.

Зависит только от NumPy: функции можно отправлять в ProcessPoolExecutor,
и дочерний процесс не будет загружать OpenCV / ONNX Runtime / модели.
"""

import concurrent.futures
import threading

import numpy as np

from face_config import MATH_WORKERS

__all__ = [
    "cluster_contacts", "intersect_clusters", "to_unit_matrix",
    "similarity_threshold", "get_math_pool", "shutdown_math_pool",
]

_CLUSTER_BLOCK = 256


def similarity_threshold(threshold: float) -> float:
    """Порог дистанции (< 0.40) переводится в порог косинусного сходства,
    результат ограничивается диапазоном [0.45, 0.75] (как в исходной логике)."""
    threshold = float(threshold)
    min_sim = (1.0 - threshold) if threshold < 0.40 else threshold
    return max(0.45, min(0.75, min_sim))


def _as_vector(raw):
    if raw is None:
        return None
    if hasattr(raw, "to_numpy"):
        raw = raw.to_numpy()
    try:
        vec = np.asarray(raw, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    return vec if vec.size else None


def to_unit_matrix(vectors: list):
    """Список векторов -> (матрица (N, D) единичной длины, индексы валидных).

    Отбрасываются: None, неверная размерность, NaN/Inf, нулевые векторы.
    Один NaN раньше «отравлял» все сравнения: argmax возвращал NaN-центр,
    и каждое следующее лицо становилось отдельным кластером.
    """
    dims = {}
    parsed = []
    for vec in vectors:
        v = _as_vector(vec)
        parsed.append(v)
        if v is not None:
            dims[v.size] = dims.get(v.size, 0) + 1
    if not dims:
        return np.empty((0, 0), dtype=np.float32), []
    dim = max(dims, key=dims.get)  # основная размерность эмбеддингов

    rows, index = [], []
    for i, v in enumerate(parsed):
        if v is None or v.size != dim or not np.isfinite(v).all():
            continue
        n = float(np.linalg.norm(v))
        if n <= 1e-12:
            continue
        rows.append(v / n)
        index.append(i)
    if not rows:
        return np.empty((0, dim), dtype=np.float32), []
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float32), index


def _leader_clustering(emb: np.ndarray, min_sim: float) -> list:
    """Последовательная «лидерная» кластеризация, блочно-векторизованная.

    Семантика совпадает с исходной: каждое лицо идёт в кластер с наибольшим
    сходством к лидеру (первому элементу), если оно >= min_sim, иначе
    становится лидером нового кластера. При равенстве выигрывает более ранний
    кластер (как у np.argmax).

    Сложность прежняя O(N*K*D), но вместо N матрично-векторных умножений с
    пересборкой матрицы центров (np.vstack на каждой итерации) — блоки по 256
    через GEMM и предвыделенная матрица центров.
    """
    n, dim = emb.shape
    centers = np.empty((n, dim), dtype=np.float32)
    members = []
    k = 0
    for start in range(0, n, _CLUSTER_BLOCK):
        block = emb[start:start + _CLUSTER_BLOCK]
        b = block.shape[0]
        if k:
            sims = block @ centers[:k].T
            best_old = sims.argmax(axis=1)
            best_old_val = sims[np.arange(b), best_old]
        else:
            best_old = np.zeros(b, dtype=np.int64)
            best_old_val = np.full(b, -np.inf, dtype=np.float32)
        block_first_new = k
        for j in range(b):
            best_idx = int(best_old[j])
            best_val = float(best_old_val[j])
            if k > block_first_new:
                new_sims = centers[block_first_new:k] @ block[j]
                nj = int(new_sims.argmax())
                if float(new_sims[nj]) > best_val:
                    best_idx, best_val = block_first_new + nj, float(new_sims[nj])
            if best_val >= min_sim:
                members[best_idx].append(start + j)
            else:
                centers[k] = block[j]
                members.append([start + j])
                k += 1
    return members


def cluster_contacts(companions: list, cluster_threshold: float) -> list:
    """Кластеризация лиц-«компаньонов» по эмбеддингам.

    Вход: список dict с ключом 'embedding' (list / ndarray / объект с to_numpy()).
    Выход: список кластеров (списков dict-копий), у каждого элемента 'embedding'
    заменён на нормированный list[float]; первый элемент кластера — его лидер.
    Кластеры отсортированы по числу уникальных page_url, затем по размеру.
    Исходные dict не изменяются.
    """
    if not companions:
        return []
    min_sim = similarity_threshold(cluster_threshold)

    emb, valid = to_unit_matrix([c.get("embedding") if isinstance(c, dict) else None
                                 for c in companions])
    if not valid:
        return []

    clusters = []
    for idx_list in _leader_clustering(emb, min_sim):
        cluster_items = []
        for row in idx_list:
            item = dict(companions[valid[row]])
            item["embedding"] = emb[row].tolist()
            cluster_items.append(item)
        clusters.append(cluster_items)

    clusters.sort(key=lambda c: (len({f.get("page_url") for f in c}), len(c)), reverse=True)
    return clusters


def _face_key(face):
    if isinstance(face, dict):
        for key in ("id", "crop_path"):
            value = face.get(key)
            if value is not None:
                return (key, value)
    return ("obj", id(face))


def intersect_clusters(clusters_a: list, clusters_b: list, threshold: float) -> list:
    """Сопоставление кластеров двух людей по лидерам (матрица (M, D) @ (D, N)).

    Исправлено по сравнению с исходником: раньше кластер A пропускался целиком,
    если его лучший B уже был занят, — даже когда второй по сходству B выше
    порога; а более ранний A с меньшим сходством «отбирал» B у более похожего.
    Теперь — глобальное жадное сопоставление 1-к-1 по убыванию сходства.
    Порядок результата — порядок кластеров A (как раньше).
    """
    if not clusters_a or not clusters_b:
        return []
    min_sim = similarity_threshold(threshold)

    def leaders(clusters):
        return [c[0].get("embedding") if c and isinstance(c[0], dict) else None
                for c in clusters]

    emb_a, idx_a = to_unit_matrix(leaders(clusters_a))
    emb_b, idx_b = to_unit_matrix(leaders(clusters_b))
    if not idx_a or not idx_b or emb_a.shape[1] != emb_b.shape[1]:
        return []

    sim = emb_a @ emb_b.T
    rows, cols = np.nonzero(sim >= min_sim)
    if rows.size == 0:
        return []
    vals = sim[rows, cols]
    # по убыванию сходства; при равенстве — меньший индекс A, затем B
    order = np.lexsort((cols, rows, -vals))

    used_a, used_b, matches = set(), set(), []
    for o in order:
        ra, rb = int(rows[o]), int(cols[o])
        if ra in used_a or rb in used_b:
            continue
        used_a.add(ra)
        used_b.add(rb)
        matches.append((idx_a[ra], idx_b[rb], float(vals[o])))
    matches.sort(key=lambda m: m[0])

    result = []
    for ia, ib, best_sim in matches:
        cluster_a = clusters_a[ia]
        cluster_b = clusters_b[ib]
        seen, unique_cluster = set(), []
        for face in list(cluster_a) + list(cluster_b):
            key = _face_key(face)
            if key not in seen:
                seen.add(key)
                unique_cluster.append(face)
        result.append({
            "contact_faces": unique_cluster,
            "cluster_a": cluster_a,
            "cluster_b": cluster_b,
            "similarity": round(best_sim * 100, 1),
        })
    return result


# --- Общий пул процессов (создаётся лениво, один на всё приложение) ----------------
_MATH_POOL = None
_MATH_POOL_LOCK = threading.Lock()


def get_math_pool() -> concurrent.futures.ProcessPoolExecutor:
    """Один ProcessPoolExecutor на процесс. Раньше core.py и semaphors.py
    создавали по своему пулу при импорте — 4 процесса вместо 2."""
    global _MATH_POOL
    if _MATH_POOL is None:
        with _MATH_POOL_LOCK:
            if _MATH_POOL is None:
                _MATH_POOL = concurrent.futures.ProcessPoolExecutor(max_workers=MATH_WORKERS)
    return _MATH_POOL


def shutdown_math_pool(wait: bool = True) -> None:
    global _MATH_POOL
    with _MATH_POOL_LOCK:
        pool, _MATH_POOL = _MATH_POOL, None
    if pool is not None:
        pool.shutdown(wait=wait, cancel_futures=True)
