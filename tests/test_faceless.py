"""
Тесты. Запуск:  python -m pytest -q tests

Тесты с моделями запускаются, если найдены детектор и AdaFace
(FACE_DET_MODEL / FACE_ADAFACE_PATH или стандартные пути) и тестовые фото
insightface; иначе пропускаются.
"""

import asyncio
import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import core  # noqa: E402
import face_config as cfg  # noqa: E402
import face_math  # noqa: E402


# ============================================================================ decode
def _jpeg(img, q=90):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def test_decode_rejects_garbage():
    assert core.decode_image(b"") is None
    assert core.decode_image(None) is None
    assert core.decode_image(b"GIF89a" + b"\x00" * 100) is None
    assert core.decode_image(b"<!DOCTYPE html><html>" + b" " * 100) is None
    assert core.decode_image(b"\n  <html>" + b" " * 100) is None
    assert core.decode_image(os.urandom(5000)) is None


def test_decode_truncated_jpeg_does_not_raise():
    data = _jpeg(np.random.randint(0, 255, (600, 800, 3), np.uint8))
    for cut in (10, 100, len(data) // 2):
        img = core.decode_image(data[:cut])
        assert img is None or img.ndim == 3


@pytest.mark.parametrize("w,h", [(4000, 3000), (2600, 1300), (1300, 2600), (1281, 700), (640, 480), (5000, 5000)])
def test_decode_jpeg_size_matches_full_decode(w, h):
    img = np.random.randint(0, 255, (h, w, 3), np.uint8)
    data = _jpeg(img)
    assert core._jpeg_size(memoryview(data)) == (w, h)
    out = core.decode_image(data)
    longest = max(w, h)
    if longest > cfg.MAX_DIM:
        s = cfg.MAX_DIM / float(longest)
        assert out.shape[:2] == (int(h * s), int(w * s))
    else:
        assert out.shape[:2] == (h, w)


def test_decode_png_and_bytes_types():
    img = np.random.randint(0, 255, (300, 200, 3), np.uint8)
    data = cv2.imencode(".png", img)[1].tobytes()
    assert core._png_size(data[:32]) == (200, 300)
    for buf in (data, bytearray(data), memoryview(data)):
        out = core.decode_image(buf)
        assert out.shape == (300, 200, 3)
        assert np.array_equal(out, img)


def test_decode_pixel_bomb_rejected_before_decoding():
    img = np.zeros((2000, 2000, 3), np.uint8)
    data = _jpeg(img)
    assert core.decode_image(data, max_pixels=1_000_000) is None
    assert core.decode_image(data) is not None


# ============================================================================ alignment
def test_estimate_norm_matches_skimage():
    trans = pytest.importorskip("skimage.transform")
    rng = np.random.default_rng(0)
    for _ in range(50):
        lmk = (core._ARCFACE_DST * rng.uniform(0.5, 4) + rng.uniform(0, 500, 2)
               + rng.normal(0, 3, (5, 2))).astype(np.float32)
        theta = rng.uniform(-0.6, 0.6)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], np.float32)
        lmk = lmk @ rot.T
        for size in (112, 224):
            t = trans.SimilarityTransform()
            dst = core._ARCFACE_DST * (size / 112.0)
            t.estimate(lmk, dst)
            ours = core.estimate_norm(lmk, size)
            assert np.allclose(ours, t.params[:2], atol=1e-6)


def test_estimate_norm_degenerate():
    assert core.estimate_norm(np.zeros((5, 2))) is None
    assert core.estimate_norm(np.full((5, 2), np.nan)) is None


# ============================================================================ math
def _ref_cluster(companions, cluster_threshold):
    """Исходная реализация (для проверки эквивалентности)."""
    min_sim = face_math.similarity_threshold(cluster_threshold)
    embeddings, valid = [], []
    for c in companions:
        vec = np.asarray(c["embedding"], dtype=np.float32)
        vec = vec / np.linalg.norm(vec)
        embeddings.append(vec)
        valid.append(dict(c, embedding_np=vec))
    clusters_indices, centers = [], []
    for idx, emb in enumerate(np.vstack(embeddings)):
        if not centers:
            clusters_indices.append([idx]); centers.append(emb); continue
        sims = np.dot(np.vstack(centers), emb)
        b = int(np.argmax(sims))
        if sims[b] >= min_sim:
            clusters_indices[b].append(idx)
        else:
            clusters_indices.append([idx]); centers.append(emb)
    clusters = []
    for c_idx in clusters_indices:
        items = []
        for i in c_idx:
            it = valid[i]
            it["embedding"] = it.pop("embedding_np").tolist()
            items.append(it)
        clusters.append(items)
    clusters.sort(key=lambda c: (len(set(f.get("page_url") for f in c)), len(c)), reverse=True)
    return clusters


def _synthetic_faces(n_people=40, per_person=30, dim=512, noise=0.9, seed=0):
    rng = np.random.default_rng(seed)
    people = rng.normal(size=(n_people, dim))
    out = []
    for i in range(n_people * per_person):
        p = rng.integers(n_people)
        v = people[p] + rng.normal(scale=noise, size=dim)
        out.append({"id": i, "page_url": f"u{rng.integers(50)}", "embedding": v.tolist(), "person": int(p)})
    return out


def _cluster_ids(clusters):
    return [[f["id"] for f in c] for c in clusters]


@pytest.mark.parametrize("thr", [0.29, 0.5, 0.6])
def test_cluster_matches_original(thr):
    faces = _synthetic_faces()
    assert _cluster_ids(face_math.cluster_contacts(faces, thr)) == _cluster_ids(_ref_cluster(faces, thr))


def test_cluster_does_not_mutate_input_and_normalizes():
    faces = _synthetic_faces(5, 4)
    before = [list(f["embedding"]) for f in faces]
    clusters = face_math.cluster_contacts(faces, 0.5)
    assert [f["embedding"] for f in faces] == before
    for c in clusters:
        for f in c:
            assert abs(np.linalg.norm(f["embedding"]) - 1.0) < 1e-5


def test_cluster_robust_to_bad_embeddings():
    faces = _synthetic_faces(3, 10, noise=0.3)
    good = face_math.cluster_contacts(faces, 0.5)
    bad = [{"id": "nan", "embedding": [float("nan")] * 512},
           {"id": "zero", "embedding": [0.0] * 512},
           {"id": "short", "embedding": [1.0] * 10},
           {"id": "none", "embedding": None},
           {"id": "missing"}]
    # раньше один NaN первым элементом превращал каждое лицо в отдельный кластер
    noisy = face_math.cluster_contacts(bad[:1] + faces + bad[1:], 0.5)
    assert _cluster_ids(noisy) == _cluster_ids(good)
    assert len(good) == 3


def test_intersect_global_matching_beats_greedy():
    b0 = np.array([1.0, 0.0, 0.0])
    b1 = np.array([0.6, 0.8, 0.0])
    a0 = np.array([0.9, 0.2, np.sqrt(1 - 0.81 - 0.04)])   # a0·b0=0.90, a0·b1=0.70
    a1 = np.array([0.95, 0.0, np.sqrt(1 - 0.9025)])       # a1·b0=0.95, a1·b1=0.57
    # Старый код: a0 забирает b0 (0.90), у a1 лучший b0 уже занят -> a1 пропущен.

    def cl(fid, v):
        return [{"id": fid, "embedding": v.tolist()}]
    A = [cl("a0", a0), cl("a1", a1)]
    B = [cl("b0", b0), cl("b1", b1)]
    res = face_math.intersect_clusters(A, B, 0.5)
    pairs = [(r["cluster_a"][0]["id"], r["cluster_b"][0]["id"]) for r in res]
    assert pairs == [("a0", "b1"), ("a1", "b0")]   # старый код: только [("a0", "b0")]


def test_intersect_edge_cases():
    assert face_math.intersect_clusters([], [[{"id": 1, "embedding": [1, 0]}]], 0.5) == []
    assert face_math.intersect_clusters([[]], [[{"id": 1, "embedding": [1, 0]}]], 0.5) == []
    res = face_math.intersect_clusters([[{"embedding": [1, 0]}]], [[{"embedding": [1, 0]}]], 0.5)
    assert len(res) == 1 and res[0]["similarity"] == 100.0


def test_math_functions_are_picklable_for_process_pool():
    import pickle
    f = pickle.loads(pickle.dumps(core.FaceEngine._cluster_contacts_cpu))
    assert f is face_math.cluster_contacts
    assert pickle.loads(pickle.dumps(core.FaceEngine._intersect_clusters_cpu)) is face_math.intersect_clusters


# ============================================================================ pool (fake engine)
class _FakeEngine:
    def __init__(self, delay):
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()
        self.finished = []
        self.wrote = []

    def get_faces_from_bytes(self, img_bytes, save_dir, prefix, cancel=None):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            t_end = time.monotonic() + self.delay
            while time.monotonic() < t_end:
                time.sleep(0.005)
            core._check(cancel)           # контрольная точка перед записью
            self.wrote.append(prefix)
            return [{"prefix": prefix}]
        finally:
            with self.lock:
                self.active -= 1
                self.finished.append(prefix)


def _fake_pool(n, delay):
    pool = core.FaceEnginePool(pool_size=n, intra_threads=1)
    eng = _FakeEngine(delay)

    async def init():
        for _ in range(n):
            pool._engines.put(eng)
        pool._executor = core.concurrent.futures.ThreadPoolExecutor(max_workers=n)
        pool._slots = core._PrioritySlots(n)
        pool._initialized = True
    return pool, eng, init


def test_pool_limits_concurrency_and_no_false_timeouts():
    async def main():
        pool, eng, init = _fake_pool(3, 0.05)
        await init()
        # 30 задач по 50 мс при 3 воркерах ≈ 0.5 с; таймаут 0.2 с не должен сработать,
        # т.к. время в очереди не считается
        res = await asyncio.gather(*(pool.extract_faces(b"x", "/tmp", f"p{i}", timeout=0.2) for i in range(30)))
        await pool.close()
        return res, eng
    res, eng = asyncio.run(main())
    assert all(r and r[0]["prefix"] == f"p{i}" for i, r in enumerate(res))
    assert eng.max_active == 3


def test_pool_timeout_cancels_work_and_frees_slot():
    async def main():
        pool, eng, init = _fake_pool(1, 0.3)
        await init()
        r1 = await pool.extract_faces(b"x", "/tmp", "slow", timeout=0.05)
        # слот вернётся только после фактического завершения потока — следующая
        # задача не ловит ложный таймаут
        eng.delay = 0.01
        r2 = await pool.extract_faces(b"x", "/tmp", "next", timeout=0.2)
        await pool.close()
        return r1, r2, eng
    r1, r2, eng = asyncio.run(main())
    assert r1 == []
    assert r2 == [{"prefix": "next"}]
    assert "slow" in eng.finished and "slow" not in eng.wrote   # отмена до записи


def test_pool_caller_cancellation_propagates():
    async def main():
        pool, eng, init = _fake_pool(1, 0.2)
        await init()
        task = asyncio.ensure_future(pool.extract_faces(b"x", "/tmp", "c", timeout=5))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        r = await pool.extract_faces(b"x", "/tmp", "after", timeout=5)
        await pool.close()
        return r, eng
    r, eng = asyncio.run(main())
    assert r == [{"prefix": "after"}]
    assert "c" not in eng.wrote


# ============================================================================ real models
def _sample_images():
    try:
        import insightface
    except ImportError:
        return None
    d = os.path.join(os.path.dirname(insightface.__file__), "data", "images")
    p = os.path.join(d, "t1.jpg")
    return d if os.path.exists(p) else None


_MODELS_OK = os.path.exists(cfg.DET_MODEL_PATH) and os.path.exists(cfg.ADAFACE_PATH)
needs_models = pytest.mark.skipif(not (_MODELS_OK and _sample_images()),
                                  reason="нет моделей или тестовых фото insightface")


@pytest.fixture(scope="module")
def engine():
    return core.FaceEngine()


@needs_models
def test_extract_faces_real(engine, tmp_path):
    data = open(os.path.join(_sample_images(), "t1.jpg"), "rb").read()
    res = engine.get_faces_from_bytes(data, str(tmp_path), "t1")
    assert len(res) >= 5
    img = core.decode_image(data)
    det, _ = engine.detector.detect(img, cfg.DET_SIZE)
    for r in res:
        assert len(r["embedding"]) == 512
        assert abs(np.linalg.norm(r["embedding"]) - 1) < 1e-4
        assert os.path.exists(r["crop_path"]) and cv2.imread(r["crop_path"]).shape == (224, 224, 3)
        i = int(r["crop_path"].rsplit("_", 1)[1].split(".")[0])
        # quality считается по bbox именно этого лица
        w, h = det[i, 2] - det[i, 0], det[i, 3] - det[i, 1]
        assert r["quality"] <= w * h * det[i, 4] * core.FACE_MIN_BLUR * 10 * 1.0001
    assert not [f for _, _, fs in os.walk(tmp_path) for f in fs if f.endswith(".tmp")]
    # детерминизм
    again = engine.get_faces_from_bytes(data, str(tmp_path), "t1")
    assert [r["embedding"] for r in again] == [r["embedding"] for r in res]


@needs_models
def test_batch_equals_single(engine):
    rng = np.random.default_rng(1)
    faces = [rng.integers(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(5)]
    batched = engine.get_embeddings(faces)
    single = np.vstack([engine._get_adaface_embedding(f) for f in faces])
    assert np.allclose(batched, single, atol=1e-4)


@needs_models
def test_detector_matches_insightface_exactly_without_downscale(engine):
    scrfd_mod = pytest.importorskip("insightface.model_zoo.scrfd")
    img = cv2.imread(os.path.join(_sample_images(), "t1.jpg"))
    small = cv2.resize(img, (320, int(img.shape[0] * 320 / img.shape[1])))
    ref = scrfd_mod.SCRFD(cfg.DET_MODEL_PATH)
    ref.prepare(0, input_size=(320, 320), det_thresh=cfg.DET_THRESH, nms_thresh=cfg.NMS_THRESH)
    d_ref, k_ref = ref.detect(small, input_size=(320, 320))
    d_new, k_new = engine.detector.detect(small, 320)
    assert d_ref.shape == d_new.shape
    assert np.abs(d_ref - d_new).max() < 1e-3 and np.abs(k_ref - k_new).max() < 1e-3


@needs_models
def test_search_and_compare(engine, tmp_path):
    path = os.path.join(_sample_images(), "Tom_Hanks_54745.png")
    r = engine.extract_search_face(path, str(tmp_path), "q")
    assert r and len(r["embedding"]) == 512 and os.path.exists(r["crop_path"])
    assert engine.extract_search_face(str(tmp_path / "missing.jpg"), str(tmp_path), "m") is None

    async def main():
        pool = core.FaceEnginePool(pool_size=2)
        out = await pool.compare_two_faces(path, path, str(tmp_path), "cmp")
        await pool.close()
        return out
    out = asyncio.run(main())
    assert out["status"] == "success" and out["level"] == "high" and out["raw_cosine"] > 0.99


@needs_models
def test_feature_norm_and_face_cap(engine, tmp_path, monkeypatch):
    data = open(os.path.join(_sample_images(), "t1.jpg"), "rb").read()
    full = engine.get_faces_from_bytes(data, str(tmp_path), "all")
    assert "feature_norm" not in full[0]                 # формат по умолчанию не меняется
    monkeypatch.setattr(cfg, "RETURN_FEATURE_NORM", True)
    monkeypatch.setattr(cfg, "MAX_FACES_PER_IMAGE", 2)
    capped = engine.get_faces_from_bytes(data, str(tmp_path), "cap")
    assert len(capped) == 2 and all(r["feature_norm"] > 0 for r in capped)
    best = sorted((r["quality"] for r in full), reverse=True)[:2]
    assert sorted((r["quality"] for r in capped), reverse=True) == pytest.approx(best)


@needs_models
def test_embedding_model_id(engine):
    mid = engine.embedding_model_id
    assert len(mid) == 16 and mid == engine.embedding_model_id
    other = core._file_fingerprint([engine.adaface_path + ".data", engine.adaface_path],
                                   f"rgb={int(not engine.embedder.swap_rb)};crop=224->112")
    assert other != mid                                   # RGB и BGR — разные пространства


def test_missing_external_data_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # onnx проверяет location относительно текущей папки
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    w = numpy_helper.from_array(np.ones((512, 3 * 112 * 112), np.float32), "w")
    graph = helper.make_graph(
        [helper.make_node("Flatten", ["input"], ["f"]), helper.make_node("Gemm", ["f", "w"], ["output"], transB=1)],
        "g", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 112, 112])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 512])], [w])
    path = str(tmp_path / "adaface.onnx")
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10                                 # как у вашей модели
    onnx.save_model(model, path, save_as_external_data=True,
                    location="adaface.onnx.data", size_threshold=0)
    emb = core.AdaFaceEmbedder(core._make_session(path, 1))
    assert emb.input_name == "input" and emb.dim == 512 and not emb.dynamic_batch
    os.remove(path + ".data")
    with pytest.raises(FileNotFoundError, match="adaface.onnx.data"):
        core._make_session(path, 1)


def test_make_dynamic_fixes_hardcoded_reshape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # onnx проверяет location относительно текущей папки
    onnx = pytest.importorskip("onnx")
    import argparse
    from onnx import TensorProto, helper, numpy_helper
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    import adaface_tool

    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.normal(size=(512, 3, 1, 1)).astype(np.float32), "w")
    shape = numpy_helper.from_array(np.array([1, -1], np.int64), "shape")   # зашитый батч, как в экспорте torch
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "w"], ["c"]),
         helper.make_node("GlobalAveragePool", ["c"], ["g"]),
         helper.make_node("Reshape", ["g", "shape"], ["output"], allowzero=1)],   # как torch.export
        "g", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 112, 112])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 512])], [w, shape])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    src = str(tmp_path / "adaface.onnx")
    # как в реальном экспорте: крупные веса во внешнем .data, мелкие тензоры — внутри
    onnx.save_model(model, src, save_as_external_data=True, location="adaface.onnx.data", size_threshold=1024)
    assert os.path.exists(src + ".data")

    out = str(tmp_path / "adaface_dyn.onnx")
    adaface_tool.cmd_make_dynamic(argparse.Namespace(model=src, out=out, crops=None))
    emb = core.AdaFaceEmbedder(core._make_session(out, 1))
    assert emb.dynamic_batch
    faces = [rng.integers(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(3)]
    ref = core.AdaFaceEmbedder(core._make_session(src, 1))
    assert np.allclose(emb.embed(faces), np.vstack([ref.embed([f]) for f in faces]), atol=1e-5)


def test_ftz_enabled_per_thread():
    import platform
    if not (platform.system() == "Linux" and platform.machine() == "x86_64"):
        pytest.skip("FTZ через MXCSR — только Linux x86-64")
    res = {}

    def worker():
        res["before"] = core._mxcsr_get()
        res["ok"] = core.ensure_ftz_current_thread()
        res["after"] = core._mxcsr_get()
    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert res["ok"] and res["after"] & 0x8040 == 0x8040
    assert core._mxcsr_get() & 0x8040 != 0x8040 or res["before"] & 0x8040   # главный поток не тронут


# ============================================================================ приоритет поиска
def test_search_priority_does_not_stall_bulk():
    """Поиск эталона не должен останавливать массовую обработку на свободных воркерах."""
    class Eng:
        def get_faces_from_bytes(self, b, d, p, cancel=None):
            time.sleep(0.05)
            return [p]

        def extract_search_face(self, path, d, p, cancel=None):
            time.sleep(0.6)
            return {"p": p}

    async def main():
        pool = core.FaceEnginePool(pool_size=4, intra_threads=1)
        for _ in range(4):
            pool._engines.put(Eng())
        pool._executor = core.concurrent.futures.ThreadPoolExecutor(max_workers=4)
        pool._slots = core._PrioritySlots(4)
        pool._initialized = True
        done, stop = [], False

        async def bulk(i):
            while not stop:
                await pool.extract_faces(b"x", "/tmp", f"b{i}", timeout=10)
                done.append(time.monotonic())
        tasks = [asyncio.ensure_future(bulk(i)) for i in range(8)]
        await asyncio.sleep(0.3)
        t0 = time.monotonic()
        await pool.extract_search_face("q", "/tmp", "q")
        t1 = time.monotonic()
        stop = True
        await asyncio.gather(*tasks)
        await pool.close()
        return sum(1 for t in done if t0 < t < t1), t1 - t0
    during, dur = asyncio.run(main())
    assert during >= 0.5 * 3 * dur / 0.05, during     # 3 свободных воркера продолжают работу


def test_priority_slots_order_and_cancellation():
    async def main():
        slots = core._PrioritySlots(1)
        await slots.acquire()                       # единственный слот занят
        order = []

        async def waiter(name, high):
            await slots.acquire(high)
            order.append(name)
            slots.release()
        low = asyncio.ensure_future(waiter("low", False))
        await asyncio.sleep(0)
        cancelled = asyncio.ensure_future(waiter("cancelled", True))
        high = asyncio.ensure_future(waiter("high", True))
        await asyncio.sleep(0)
        cancelled.cancel()                          # отмена ожидания не должна терять слот
        await asyncio.sleep(0)
        slots.release()
        await asyncio.gather(low, high)
        return order, slots.free
    order, free = asyncio.run(main())
    assert order == ["high", "low"]                 # приоритетный — первым, хотя пришёл позже
    assert free == 1                                # слот не потерян
