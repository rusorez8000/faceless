#core.py
"""
Извлечение лиц (SCRFD) и эмбеддингов (AdaFace) на CPU через ONNX Runtime.

Оптимизировано под многоядерный x86 без GPU (по умолчанию — i9-9900K):

* По одному воркеру на физическое ядро, у каждого 1 поток ORT. Нет
  переподписки (раньше: 4 движка x 8 потоков детектора по умолчанию + потоки
  AdaFace = 40+ потоков на 16 логических CPU).
* При intra_threads == 1 сессии ORT общие для всех воркеров: Run()
  потокобезопасен, веса в памяти один раз, мьютексов нет.
* Собственная реализация SCRFD (тот же алгоритм, что у insightface 0.7.x):
  без зависимости от версии insightface, декодируются только anchor-ы выше
  порога, ресайз с антиалиасингом.
* JPEG декодируется сразу в уменьшенном виде (DCT-scaling libjpeg-turbo)
  — фото 4000x3000 декодируется в 2-4 раза быстрее. Защита от pixel bomb.
* Эмбеддинги всех лиц фото считаются одним батчем (если модель позволяет).
* Таймаут реально освобождает ресурсы: задача получает сигнал отмены,
  слот возвращается в пул только после фактического завершения потока, кропы
  отменённой задачи на диск не пишутся.
* Запись кропов атомарная (tmp + os.replace) — никаких битых JPEG при сбое.

Публичный API и формат результатов сохранены: FaceEngine, FaceEnginePool,
get_engine_pool(), extract_faces / extract_search_face / compare_two_faces,
FaceEngine._cluster_contacts_cpu / _intersect_clusters_cpu, MATH_POOL.
Предобработка для AdaFace (кроп 224 -> resize 112, порядок каналов) не
изменена: эмбеддинги совместимы с уже накопленной базой.
"""

import os

from face_config import MAX_PIXELS

# Ограничиваем потоки BLAS/OpenMP до импорта numpy/cv2: параллелизм даёт пул
# воркеров, а вложенные пулы потоков только мешают друг другу.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "")
os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_PIXELS))

import asyncio
import collections
import concurrent.futures
import hashlib
import logging
import queue
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort

import face_config as cfg
from face_math import (cluster_contacts, intersect_clusters, get_math_pool,
                       shutdown_math_pool)

cv2.setNumThreads(0)          # 0 = без внутренних потоков OpenCV
cv2.ocl.setUseOpenCL(False)
ort.set_default_logger_severity(3)

logger = logging.getLogger(__name__)

__all__ = [
    "FaceEngine", "FaceEnginePool", "get_engine_pool", "decode_image",
    "estimate_norm", "norm_crop", "ScrfdDetector", "AdaFaceEmbedder",
    "ensure_ftz_current_thread",
    "FACE_MIN_SIZE", "FACE_MIN_BLUR", "FACE_MATCH_THRESHOLD", "MATH_POOL",
    "shutdown_math_pool",
]

# --- КОНСТАНТЫ НАСТРОЕК ---
FACE_MIN_SIZE = 28
FACE_MIN_BLUR = 35.0
FACE_MATCH_THRESHOLD = 0.4

CROP_SIZE = 224
EMB_SIZE = 112

# Единый семафор для CPU-анализа (общий с semaphors.py)
try:
    from semaphors import _cpu_analysis_sem
except ImportError:
    _cpu_analysis_sem = asyncio.Semaphore(4)


def __getattr__(name):
    # MATH_POOL создаётся лениво и один на всё приложение (общий с semaphors.py)
    if name == "MATH_POOL":
        return get_math_pool()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# =============================================================================
# Декодирование изображений
# =============================================================================

_JPEG_SOF = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
_JPEG_REDUCED = ((8, cv2.IMREAD_REDUCED_COLOR_8),
                 (4, cv2.IMREAD_REDUCED_COLOR_4),
                 (2, cv2.IMREAD_REDUCED_COLOR_2))


def _jpeg_size(buf) -> tuple:
    """(width, height) из маркера SOF без декодирования; None, если не найден."""
    n = len(buf)
    i = 2
    for _ in range(4096):
        while i < n and buf[i] != 0xFF:
            i += 1
        while i < n and buf[i] == 0xFF:          # fill bytes
            i += 1
        if i >= n:
            return None
        marker = buf[i]
        i += 1
        if marker == 0xD8 or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue                              # маркеры без длины
        if marker == 0xD9 or i + 2 > n:
            return None
        seg_len = (buf[i] << 8) | buf[i + 1]
        if seg_len < 2:
            return None
        if marker in _JPEG_SOF:
            if i + 7 > n:
                return None
            h = (buf[i + 3] << 8) | buf[i + 4]
            w = (buf[i + 5] << 8) | buf[i + 6]
            return (w, h) if w and h else None
        i += seg_len
    return None


def _png_size(buf) -> tuple:
    if len(buf) >= 24 and bytes(buf[12:16]) == b"IHDR":
        w = int.from_bytes(bytes(buf[16:20]), "big")
        h = int.from_bytes(bytes(buf[20:24]), "big")
        return (w, h)
    return None


def _is_not_image(head: bytes) -> bool:
    if head.startswith(b"GIF"):
        return True
    stripped = head.lstrip()
    return stripped.startswith(b"<") or b"html" in head[:20].lower()


def decode_image(data, max_dim: int = None, max_pixels: int = None):
    """bytes/bytearray/memoryview -> BGR uint8 (H, W, 3) с длинной стороной <= max_dim.

    * GIF / HTML / мусор -> None (без исключений).
    * Слишком большие картинки (pixel bomb) отбрасываются до декодирования.
    * JPEG декодируется сразу с уменьшением 1/2, 1/4, 1/8 так, чтобы длинная
      сторона осталась >= max_dim, затем INTER_AREA до max_dim. Итоговый размер
      тот же, что и при полном декодировании.
    * EXIF-ориентация применяется (IMREAD_COLOR).
    """
    max_dim = cfg.MAX_DIM if max_dim is None else max_dim
    max_pixels = cfg.MAX_PIXELS if max_pixels is None else max_pixels
    if not data or len(data) < 32:
        return None
    head = bytes(data[:32])
    if _is_not_image(head):
        return None

    flag = cv2.IMREAD_COLOR
    size = None
    if head[:3] == b"\xff\xd8\xff":
        size = _jpeg_size(memoryview(data))
    elif head[:8] == b"\x89PNG\r\n\x1a\n":
        size = _png_size(head)
    if size is not None:
        w, h = size
        if w * h > max_pixels:
            logger.debug("Изображение %dx%d превышает лимит пикселей, пропуск", w, h)
            return None
        if head[:3] == b"\xff\xd8\xff":
            longest = max(w, h)
            for factor, reduced_flag in _JPEG_REDUCED:
                if longest // factor >= max_dim:
                    flag = reduced_flag
                    break

    try:
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flag)
    except cv2.error:
        return None
    if img is None or img.ndim != 3 or img.shape[0] < 2 or img.shape[1] < 2:
        return None

    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return img


# =============================================================================
# Выравнивание лица (ArcFace template, как insightface.utils.face_align)
# =============================================================================

_ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def estimate_norm(lmk, image_size: int = 112):
    """Матрица подобия 2x3 (метод Umeyama, как skimage.SimilarityTransform)
    из 5 точек лица в шаблон ArcFace. None для вырожденных/неконечных точек."""
    src = np.asarray(lmk, dtype=np.float64).reshape(5, 2)
    if image_size % 112 == 0:
        ratio, diff_x = image_size / 112.0, 0.0
    else:
        ratio = image_size / 128.0
        diff_x = 8.0 * ratio
    dst = _ARCFACE_DST.astype(np.float64) * ratio
    dst[:, 0] += diff_x
    if not np.isfinite(src).all():
        return None

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_d = src - src_mean
    dst_d = dst - dst_mean
    a = dst_d.T @ src_d / 5.0
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(a) < 0:
        d[1] = -1.0
    u, s, v = np.linalg.svd(a)
    tol = s.max() * 2 * np.finfo(np.float64).eps
    rank = int(np.count_nonzero(s > tol))
    if rank == 0:
        return None
    if rank == 1:
        if np.linalg.det(u) * np.linalg.det(v) > 0:
            r = u @ v
        else:
            r = u @ np.diag([1.0, -1.0]) @ v
    else:
        r = u @ np.diag(d) @ v
    var = src_d.var(axis=0).sum()
    if var <= 0:
        return None
    scale = (s @ d) / var
    m = np.empty((2, 3), dtype=np.float64)
    m[:, :2] = r * scale
    m[:, 2] = dst_mean - scale * (r @ src_mean)
    return m if np.isfinite(m).all() else None


def norm_crop(img, landmark, image_size: int = 112):
    m = estimate_norm(landmark, image_size)
    if m is None:
        return None
    return cv2.warpAffine(img, m, (image_size, image_size), borderValue=0.0)


# =============================================================================
# ONNX Runtime
# =============================================================================

def _session_options(intra_threads: int) -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_cpu_mem_arena = True      # без арены — malloc/free на каждый тензор
    so.enable_mem_pattern = True
    so.log_severity_level = 3
    # Много сессий работают параллельно: spin-wait потоков ORT только жжёт ядра
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    # Денормализованные числа на x86 замедляют FMA в десятки раз
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    return so


_ftz_state = threading.local()
_MXCSR_FTZ_DAZ = 0x8040          # бит 15 FTZ (flush-to-zero), бит 6 DAZ (denormals-are-zero)


def _libm():
    import ctypes
    import ctypes.util
    return ctypes, ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")


def _mxcsr_get():
    """MXCSR текущего потока (Linux x86-64, glibc: fenv_t 32 байта, __mxcsr по смещению 28)."""
    ctypes, libm = _libm()
    buf = ctypes.create_string_buffer(32)
    if libm.fegetenv(buf) != 0:
        return None
    return int.from_bytes(buf.raw[28:32], "little")


def ensure_ftz_current_thread() -> bool:
    """Включает FTZ/DAZ на текущем потоке (один раз на поток).

    Зачем: на реальных лицах в свёртках IR-101 появляются денормализованные
    числа, и на x86 каждая операция с ними стоит в десятки раз дороже — замер:
    1.4 против 3.1 фото/с на одном воркере. Опция ORT
    session.set_denormal_as_zero включает FTZ лишь на потоке, создавшем
    ПЕРВУЮ сессию в процессе, — при intra_op_num_threads=1 инференс идёт в
    потоках нашего пула, где FTZ не было. Численно ничего не меняется:
    обнуляются только значения < 1.2e-38.
    """
    if getattr(_ftz_state, "on", None) is not None:
        return _ftz_state.on
    ok = False
    try:
        import platform
        if platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64"):
            ctypes, libm = _libm()
            buf = ctypes.create_string_buffer(32)
            if libm.fegetenv(buf) == 0:
                mx = int.from_bytes(buf.raw[28:32], "little") | _MXCSR_FTZ_DAZ
                ctypes.memmove(ctypes.addressof(buf) + 28, mx.to_bytes(4, "little"), 4)
                ok = libm.fesetenv(buf) == 0 and (_mxcsr_get() or 0) & _MXCSR_FTZ_DAZ == _MXCSR_FTZ_DAZ
    except Exception as e:  # noqa: BLE001 — не критично: только скорость
        logger.debug("FTZ/DAZ не включён: %s", e)
    if not ok:
        logger.debug("FTZ/DAZ недоступен на этой платформе — возможны замедления на денормалах")
    _ftz_state.on = ok
    return ok


def _make_session(path: str, intra_threads: int, providers=None) -> ort.InferenceSession:
    providers = providers or cfg.ORT_PROVIDERS
    available = set(ort.get_available_providers())
    chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
    for f in (path, path + ".data"):
        if os.path.exists(f) and os.path.getsize(f) < 1024:
            with open(f, "rb") as fh:
                if fh.read(40).startswith(b"version https://git-lfs"):
                    raise FileNotFoundError(
                        f"❌ {f} — это указатель Git LFS, а не веса модели. "
                        f"Скачайте веса: git lfs install && git lfs pull")
    try:
        # Путь (а не bytes) обязателен: ORT ищет внешние веса (*.onnx.data)
        # относительно файла модели и отображает их в память через mmap.
        return ort.InferenceSession(path, sess_options=_session_options(intra_threads),
                                    providers=chosen)
    except Exception as e:
        # По файлам, а не по тексту ошибки (в тексте есть путь — ненадёжно):
        # маленький .onnx без соседнего .data = веса лежат отдельно и не найдены.
        data = path + ".data"
        if not os.path.exists(data) and os.path.exists(path) and os.path.getsize(path) < 16 * 2**20:
            raise FileNotFoundError(
                f"❌ Не удалось загрузить внешние веса модели {path}: {e}. "
                f"Файл {os.path.basename(data)} должен лежать в той же папке, что и "
                f"{os.path.basename(path)}, с тем же именем, что при экспорте.") from e
        raise


def _resolve_det_model(path: str) -> str:
    if os.path.exists(path):
        return path
    # Модель не найдена — пробуем скачать пакет через insightface (как FaceAnalysis)
    try:
        from insightface.utils.storage import ensure_available
        model_dir = ensure_available("models", cfg.MODEL_PACK, root=cfg.MODEL_ROOT)
        candidate = os.path.join(model_dir, os.path.basename(path))
        if os.path.exists(candidate):
            return candidate
    except Exception as e:  # noqa: BLE001 — нужна понятная ошибка ниже
        logger.warning("Не удалось скачать %s через insightface: %s", cfg.MODEL_PACK, e)
    raise FileNotFoundError(
        f"❌ Модель детектора не найдена: {path}. Положите det_10g.onnx из "
        f"{cfg.MODEL_PACK} или укажите путь в FACE_DET_MODEL")


class ScrfdDetector:
    """SCRFD (det_10g и др.) — алгоритм insightface 0.7.x, потокобезопасный."""

    def __init__(self, session: ort.InferenceSession, det_thresh: float = 0.5,
                 nms_thresh: float = 0.4):
        self.session = session
        self.det_thresh = float(det_thresh)
        self.nms_thresh = float(nms_thresh)
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        outputs = session.get_outputs()
        self.output_names = [o.name for o in outputs]
        self.batched = len(outputs[0].shape) == 3
        n_out = len(outputs)
        if n_out in (6, 9):
            self.fmc, self.strides, self.num_anchors = 3, (8, 16, 32), 2
        elif n_out in (10, 15):
            self.fmc, self.strides, self.num_anchors = 5, (8, 16, 32, 64, 128), 1
        else:
            raise ValueError(f"Неизвестная архитектура SCRFD: {n_out} выходов")
        self.use_kps = n_out in (9, 15)
        self._centers = {}
        self._centers_lock = threading.Lock()

    def _anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        centers = self._centers.get(key)
        if centers is None:
            grid = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            centers = (grid * stride).reshape(-1, 2)
            if self.num_anchors > 1:
                centers = np.repeat(centers, self.num_anchors, axis=0)
            centers.setflags(write=False)
            with self._centers_lock:
                if len(self._centers) < 64:
                    self._centers[key] = centers
        return centers

    def detect(self, img: np.ndarray, size: int, det_thresh: float = None):
        """-> det (N, 5) [x1, y1, x2, y2, score] по убыванию score, kps (N, 5, 2) | None."""
        thresh = self.det_thresh if det_thresh is None else float(det_thresh)
        ensure_ftz_current_thread()
        ih, iw = img.shape[:2]
        if ih / float(iw) > 1.0:
            new_h = size
            new_w = max(1, int(new_h / (ih / float(iw))))
        else:
            new_w = size
            new_h = max(1, int(new_w * (ih / float(iw))))
        det_scale = new_h / float(ih)
        interp = cv2.INTER_AREA if new_w < iw else cv2.INTER_LINEAR
        det_img = np.zeros((size, size, 3), dtype=np.uint8)
        det_img[:new_h, :new_w] = cv2.resize(img, (new_w, new_h), interpolation=interp)
        blob = cv2.dnn.blobFromImage(det_img, 1.0 / 128.0, (size, size),
                                     (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(self.output_names, {self.input_name: blob})

        scores_l, boxes_l, kps_l = [], [], []
        fmc = self.fmc
        for idx, stride in enumerate(self.strides):
            scores = outs[idx][0] if self.batched else outs[idx]
            scores = scores.reshape(-1)
            pos = np.nonzero(scores >= thresh)[0]
            if pos.size == 0:
                continue
            centers = self._anchor_centers(size // stride, size // stride, stride)[pos]
            dist = (outs[idx + fmc][0] if self.batched else outs[idx + fmc])[pos] * stride
            boxes_l.append(np.concatenate((centers - dist[:, :2], centers + dist[:, 2:4]), axis=1))
            scores_l.append(scores[pos])
            if self.use_kps:
                kd = (outs[idx + 2 * fmc][0] if self.batched else outs[idx + 2 * fmc])[pos] * stride
                kps_l.append(kd.reshape(-1, 5, 2) + centers[:, None, :])

        if not scores_l:
            return (np.empty((0, 5), dtype=np.float32),
                    np.empty((0, 5, 2), dtype=np.float32) if self.use_kps else None)

        scores = np.concatenate(scores_l)
        order = np.argsort(-scores, kind="stable")
        det = np.empty((scores.size, 5), dtype=np.float32)
        det[:, :4] = np.concatenate(boxes_l) / det_scale
        det[:, 4] = scores
        det = det[order]
        kps = (np.concatenate(kps_l) / det_scale)[order].astype(np.float32) if self.use_kps else None

        keep = self._nms(det)
        det = det[keep]
        if kps is not None:
            kps = kps[keep]
        return det, kps

    def _nms(self, dets: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = np.arange(dets.shape[0])       # уже отсортировано по score
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            rest = order[1:]
            w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]) + 1)
            h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]) + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[rest] - inter)
            order = rest[ovr <= self.nms_thresh]
        return np.asarray(keep, dtype=np.int64)


class AdaFaceEmbedder:
    """AdaFace ONNX -> L2-нормированные эмбеддинги.

    Рассчитан на ваш экспорт AdaFace IR-101: вход `input` [1, 3, 112, 112],
    выход `output` [1, 512], веса во внешнем файле adaface.onnx.data
    (загружается через mmap, в памяти один раз на все воркеры).
    При batch=1 лица считаются по одному. Если модель переведена в динамический
    батч (tools/adaface_tool.py make-dynamic), лица одного фото идут одним
    вызовом: замер +0..9% (веса читаются один раз на несколько лиц).
    """

    def __init__(self, session: ort.InferenceSession, swap_rb: bool = True,
                 max_batch: int = 16):
        self.session = session
        self.swap_rb = bool(swap_rb)
        self.max_batch = max(1, int(max_batch))
        inp = session.get_inputs()[0]
        out = session.get_outputs()[0]
        shape = list(inp.shape)
        if len(shape) != 4 or shape[1] not in (3, "3"):
            raise ValueError(f"AdaFace: ожидается вход [N, 3, H, W], получено {inp.name} {shape}")
        if len(out.shape) != 2:
            raise ValueError(f"AdaFace: ожидается выход [N, D], получено {out.name} {out.shape}")
        self.input_name = inp.name
        self.output_name = out.name
        self.dim = out.shape[1] if isinstance(out.shape[1], int) else None
        self.dynamic_batch = not isinstance(shape[0], int) or shape[0] > 1
        self.input_size = (shape[3], shape[2]) if all(
            isinstance(x, int) for x in shape[2:4]) else (EMB_SIZE, EMB_SIZE)
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32

    def _blob(self, faces: list) -> np.ndarray:
        # (x - 127.5) / 127.5 == x / 127.5 - 1.0 — как в исходном коде
        blob = cv2.dnn.blobFromImages(faces, 1.0 / 127.5, self.input_size,
                                      (127.5, 127.5, 127.5), swapRB=self.swap_rb, crop=False)
        return blob if self.input_dtype == np.float32 else blob.astype(self.input_dtype)

    def _run(self, faces: list) -> np.ndarray:
        out = self.session.run([self.output_name], {self.input_name: self._blob(faces)})[0]
        return np.asarray(out, dtype=np.float32).reshape(len(faces), -1)

    def embed_with_norms(self, faces: list):
        """-> (эмбеддинги (N, D) единичной длины, нормы сырых признаков (N,)).

        ВНИМАНИЕ: в оригинальном AdaFace норма признака — оценка качества лица,
        но у вашего пересобранного экспорта она ведёт себя наоборот (замер на 76
        реальных лицах: Spearman с резкостью -0.37, размытие ПОВЫШАЕТ норму с
        18.9 до 22.3). Как критерий качества её не использовать.
        """
        if not faces:
            return np.empty((0, self.dim or 0), dtype=np.float32), np.empty(0, dtype=np.float32)
        ensure_ftz_current_thread()
        parts = []
        if self.dynamic_batch and len(faces) > 1:
            try:
                for s in range(0, len(faces), self.max_batch):
                    parts.append(self._run(faces[s:s + self.max_batch]))
            except Exception as e:  # noqa: BLE001 — экспорт с "фальшивым" динамическим батчем
                logger.warning("AdaFace не поддерживает батч (%s) — переключаюсь на поштучный режим", e)
                self.dynamic_batch = False
                parts = []
        if not parts:
            parts = [self._run([f]) for f in faces]
        emb = np.concatenate(parts, axis=0)
        norms = np.linalg.norm(emb, axis=1)
        np.divide(emb, norms[:, None], out=emb, where=norms[:, None] > 0)
        return emb, norms

    def embed(self, faces: list) -> np.ndarray:
        """Список BGR-кропов 112x112 -> (N, D) float32, строки единичной длины."""
        return self.embed_with_norms(faces)[0]


def _file_fingerprint(paths: list, extra: str) -> str:
    """sha256 первого существующего файла из paths (+ параметры предобработки).

    Для моделей с внешними весами хешируется .data — сами веса: граф после
    make-dynamic отличается, но эмбеддинги те же, и id тоже совпадает."""
    h = hashlib.sha256(extra.encode("utf-8"))
    for path in paths:
        if os.path.exists(path):
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            break
    return h.hexdigest()[:16]


# =============================================================================
# Отмена задач и запись кропов
# =============================================================================

class _Cancelled(Exception):
    pass


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise _Cancelled()


_made_dirs = set()


def _crop_path(save_dir: str, filename: str) -> str:
    name_hash = hashlib.md5(filename.encode("utf-8")).hexdigest()
    shard_dir = os.path.join(save_dir, name_hash[:2], name_hash[2:4])
    if shard_dir not in _made_dirs:
        os.makedirs(shard_dir, exist_ok=True)
        _made_dirs.add(shard_dir)
    return os.path.join(shard_dir, filename)


def _write_jpeg(path: str, img: np.ndarray) -> bool:
    """Атомарная запись: читатель никогда не увидит недописанный файл."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), cfg.JPEG_QUALITY])
    if not ok:
        return False
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(buf.data)
        os.replace(tmp, path)
        return True
    except OSError as e:
        logger.error("❌ Ошибка записи %s: %s", path, e)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return False


def _apply_clahe(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_chan = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def _bbox_area(det_row) -> float:
    return float((det_row[2] - det_row[0]) * (det_row[3] - det_row[1]))


# =============================================================================
# FaceEngine
# =============================================================================

class FaceEngine:
    """Детекция (SCRFD) + распознавание (AdaFace ONNX). Потокобезопасен.

    Можно использовать напрямую из синхронного кода; для asyncio — FaceEnginePool.
    """

    def __init__(self, intra_threads: int = None, det_model_path: str = None,
                 adaface_path: str = None, providers=None, warmup: bool = True):
        intra_threads = cfg.INTRA_THREADS if intra_threads is None else int(intra_threads)
        det_path = _resolve_det_model(det_model_path or cfg.DET_MODEL_PATH)
        ada_path = adaface_path or cfg.ADAFACE_PATH
        if not os.path.exists(ada_path):
            raise FileNotFoundError(
                f"❌ Файл {ada_path} не найден! Положите adaface.onnx рядом с core.py "
                f"или укажите путь в FACE_ADAFACE_PATH")

        t0 = time.perf_counter()
        self.detector = ScrfdDetector(_make_session(det_path, intra_threads, providers),
                                      det_thresh=cfg.DET_THRESH, nms_thresh=cfg.NMS_THRESH)
        self.embedder = AdaFaceEmbedder(_make_session(ada_path, intra_threads, providers),
                                        swap_rb=cfg.ADAFACE_SWAP_RB,
                                        max_batch=cfg.ADAFACE_MAX_BATCH)
        self.adaface_path = os.path.abspath(ada_path)
        self._model_id = None
        # совместимость со старым кодом, который обращался к сессии напрямую
        self.adaface_session = self.embedder.session
        self.input_name = self.embedder.input_name
        self.output_name = self.embedder.output_name
        if warmup:
            self.warmup()
        logger.info("✅ FaceEngine готов за %.2f с (SCRFD + AdaFace %s -> %s, intra_threads=%d, "
                    "батч AdaFace: %s, каналы: %s)",
                    time.perf_counter() - t0, self.input_name,
                    self.embedder.dim, intra_threads,
                    "да" if self.embedder.dynamic_batch else "нет (batch=1 в модели)",
                    "RGB" if self.embedder.swap_rb else "BGR")

    @property
    def embedding_model_id(self) -> str:
        """Отпечаток модели: sha256 весов (.data или .onnx) и предобработки.

        Храните рядом с эмбеддингами как метку происхождения. Векторы ДРУГИХ весов
        (например, arcface_r100) или другого порядка каналов несовместимы (cos ~0).
        INT8-версия той же модели получает другой id, но совместима с fp32
        (cos ~0.986, смешанный поиск проверен: tools/adaface_tool.py quantize)."""
        if self._model_id is None:
            self._model_id = _file_fingerprint(
                [self.adaface_path + ".data", self.adaface_path],
                f"rgb={int(self.embedder.swap_rb)};crop={CROP_SIZE}->{EMB_SIZE}")
        return self._model_id

    def warmup(self):
        """Первый Run в ORT медленный (аллокации арены) — делаем его при старте."""
        dummy = np.full((cfg.DET_SIZE, cfg.DET_SIZE, 3), 127, dtype=np.uint8)
        self.detector.detect(dummy, cfg.DET_SIZE)
        face = np.full((EMB_SIZE, EMB_SIZE, 3), 127, dtype=np.uint8)
        self.embedder.embed([face])
        if self.embedder.dynamic_batch:
            self.embedder.embed([face, face])   # проверяем, что батч реально работает

    # ------------------------------------------------------------------ embeddings
    def _get_adaface_embedding(self, face_img_112):
        """Эмбеддинг одного BGR-кропа 112x112 (нормированный float32)."""
        return self.embedder.embed([face_img_112])[0]

    def get_embeddings(self, faces_112: list) -> np.ndarray:
        """Батч BGR-кропов 112x112 -> (N, D) нормированных эмбеддингов."""
        return self.embedder.embed(list(faces_112))

    @staticmethod
    def _align(img, kps):
        high = norm_crop(img, kps, CROP_SIZE)
        if high is None:
            return None, None
        return high, cv2.resize(high, (EMB_SIZE, EMB_SIZE))

    # ------------------------------------------------------------------ bulk extraction
    def get_faces_from_bytes(self, img_bytes, save_dir: str, prefix: str, cancel=None):
        """Все лица с фото: [{"embedding": list, "quality": float, "crop_path": str}].

        Фильтры: размер bbox >= FACE_MIN_SIZE, резкость (дисперсия Лапласиана)
        >= FACE_MIN_BLUR. cancel — threading.Event для кооперативной отмены.
        """
        ensure_ftz_current_thread()
        img = decode_image(img_bytes)
        if img is None:
            return []
        _check(cancel)

        det, kpss = self.detector.detect(img, cfg.DET_SIZE)
        if det.shape[0] == 0 or kpss is None:
            return []

        candidates = []
        for i in range(det.shape[0]):
            width = float(det[i, 2] - det[i, 0])
            height = float(det[i, 3] - det[i, 1])
            if width < FACE_MIN_SIZE or height < FACE_MIN_SIZE:
                continue
            face_high, face_small = self._align(img, kpss[i])
            if face_high is None:
                continue
            blur_score = cv2.Laplacian(face_small, cv2.CV_64F).var()
            if blur_score < FACE_MIN_BLUR:
                continue
            capped_blur = min(blur_score, FACE_MIN_BLUR * 10.0)
            # раньше здесь бралась ширина/высота последнего лица из цикла фильтрации
            quality = width * height * float(det[i, 4]) * capped_blur
            candidates.append((i, face_high, face_small, quality))
        if not candidates:
            return []
        if 0 < cfg.MAX_FACES_PER_IMAGE < len(candidates):
            # IR-101 ~ 0.1 с CPU на лицо: на фото толпы считаем только лучшие лица
            candidates.sort(key=lambda c: c[3], reverse=True)
            candidates = sorted(candidates[:cfg.MAX_FACES_PER_IMAGE], key=lambda c: c[0])
        _check(cancel)

        embeddings, norms = self.embedder.embed_with_norms([c[2] for c in candidates])
        _check(cancel)          # отменённая задача не оставляет файлов-сирот

        results = []
        for (i, face_high, _, quality), emb, feat_norm in zip(candidates, embeddings, norms):
            crop_path = _crop_path(save_dir, f"{prefix}_face_{i}.jpg")
            if not _write_jpeg(crop_path, face_high):
                logger.error("❌ Ошибка сохранения кропа: %s", crop_path)
                continue
            item = {
                "embedding": emb.tolist(),
                "quality": float(quality),
                "crop_path": crop_path,
            }
            if cfg.RETURN_FEATURE_NORM:
                item["feature_norm"] = float(feat_norm)
            results.append(item)
        return results

    # ------------------------------------------------------------------ search face
    def _largest_face(self, img, cancel=None):
        """Каскад: 320 -> 320+CLAHE (как раньше) -> 640 -> 640+CLAHE (новое)."""
        clahe_img = None
        sizes = [cfg.DET_SIZE]
        if cfg.DET_SIZE_FALLBACK != cfg.DET_SIZE:
            sizes.append(cfg.DET_SIZE_FALLBACK)
        for size in sizes:
            for use_clahe in (False, True):
                _check(cancel)
                if use_clahe:
                    if clahe_img is None:
                        try:
                            clahe_img = _apply_clahe(img)
                        except cv2.error:
                            continue
                    src = clahe_img
                else:
                    src = img
                det, kpss = self.detector.detect(src, size)
                if det.shape[0] and kpss is not None:
                    best = max(range(det.shape[0]), key=lambda j: _bbox_area(det[j]))
                    return src, det[best], kpss[best]
        return None, None, None

    def extract_search_face(self, image_path: str, save_dir: str, prefix: str, cancel=None):
        """Самое крупное лицо эталонного фото: {"embedding": list, "crop_path": str} | None."""
        ensure_ftz_current_thread()
        try:
            with open(image_path, "rb") as f:
                data = f.read()
        except OSError as e:
            logger.error("❌ Не удалось прочитать %s: %s", image_path, e)
            return None
        img = decode_image(data)
        if img is None:
            return None

        src, _, kps = self._largest_face(img, cancel)
        if src is None:
            return None
        face_high, face_small = self._align(src, kps)
        if face_high is None:
            return None
        embeddings, norms = self.embedder.embed_with_norms([face_small])
        embedding = embeddings[0]
        _check(cancel)

        crop_path = _crop_path(save_dir, f"{prefix}_search_crop.jpg")
        if not _write_jpeg(crop_path, face_high):
            logger.error("❌ Ошибка сохранения эталона поиска: %s", crop_path)
            return None
        result = {"embedding": embedding.tolist(), "crop_path": crop_path}
        if cfg.RETURN_FEATURE_NORM:
            result["feature_norm"] = float(norms[0])
        return result

    # ------------------------------------------------------------------ math (picklable)
    _cluster_contacts_cpu = staticmethod(cluster_contacts)
    _intersect_clusters_cpu = staticmethod(intersect_clusters)


# =============================================================================
# Асинхронный пул
# =============================================================================

class _PrioritySlots:
    """Счётный семафор с двумя приоритетами (работает в потоке event loop).

    Приоритет влияет ТОЛЬКО на очередь за следующим освободившимся слотом:
    запрос поиска встаёт впереди массовой обработки, но не останавливает её на
    остальных воркерах. release() синхронный — без create_task, который мог быть
    собран сборщиком мусора и «потерять» слот.
    """

    def __init__(self, n: int):
        self._free = int(n)
        self._waiters = (collections.deque(), collections.deque())   # 0 — высокий, 1 — обычный

    @property
    def free(self) -> int:
        return self._free

    async def acquire(self, high: bool = False):
        hi, lo = self._waiters
        if self._free > 0 and not hi and (high or not lo):
            self._free -= 1
            return
        fut = asyncio.get_running_loop().create_future()
        (hi if high else lo).append(fut)
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self.release()           # слот уже был выдан — вернуть следующему
            else:
                try:
                    (hi if high else lo).remove(fut)
                except ValueError:
                    pass
            raise

    def release(self):
        for q in self._waiters:
            while q:
                fut = q.popleft()
                if not fut.done():
                    fut.set_result(None)
                    return
        self._free += 1


class FaceEnginePool:
    """asyncio-фасад: ограниченный параллелизм, честные таймауты, отдельный executor.

    * Свой ThreadPoolExecutor: инференс не забирает default executor, через
      который asyncio/aiohttp делают DNS (getaddrinfo).
    * Таймаут считается только с момента начала обработки (ожидание в очереди
      под нагрузкой не приводит к ложным таймаутам — как и раньше).
    * По таймауту задача получает сигнал отмены, а слот освобождается, только
      когда поток действительно закончил: новые задачи не встают в очередь
      executor-а «за спиной» и не ловят ложный таймаут.
    * Поиск эталона (extract_search_face) получает следующий свободный воркер вне
      очереди, массовая обработка при этом продолжается на остальных воркерах.
    """

    def __init__(self, pool_size: int = None, intra_threads: int = None):
        self.pool_size = max(1, int(pool_size or cfg.WORKERS))
        self.intra_threads = max(1, int(intra_threads or cfg.INTRA_THREADS))
        self._engines = queue.SimpleQueue()
        self._executor = None
        self._slots = None
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._closed = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    async def _lazy_init(self):
        async with self._init_lock:
            if self._initialized:
                return
            if self._closed:
                raise RuntimeError("FaceEnginePool закрыт")
            loop = asyncio.get_running_loop()
            logger.info("⏳ [EnginePool] Инициализация: %d воркеров x %d поток(а) ORT "
                        "(CPU: %d физ. ядер / %d логич.)", self.pool_size, self.intra_threads,
                        cfg.PHYSICAL_CORES, cfg.LOGICAL_CPUS)
            if self.intra_threads == 1:
                # без пулов потоков ORT сессии можно безопасно делить между воркерами
                engine = await loop.run_in_executor(None, FaceEngine, 1)
                engines = [engine] * self.pool_size
            else:
                n_build = min(self.pool_size, cfg.PHYSICAL_CORES)
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_build) as builder:
                    futs = [loop.run_in_executor(builder, FaceEngine, self.intra_threads)
                            for _ in range(self.pool_size)]
                    engines = await asyncio.gather(*futs)
            for engine in engines:
                self._engines.put(engine)
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.pool_size, thread_name_prefix="face-worker",
                initializer=ensure_ftz_current_thread)
            self._slots = _PrioritySlots(self.pool_size)
            self._initialized = True
            logger.info("✅ [EnginePool] Готов: %d воркеров", self.pool_size)

    async def start(self):
        """Явная инициализация (например, при старте приложения)."""
        await self._lazy_init()

    @staticmethod
    def _call(engine, method: str, args: tuple, cancel: threading.Event):
        try:
            return getattr(engine, method)(*args, cancel=cancel)
        except _Cancelled:
            return None

    async def _run(self, method: str, args: tuple, timeout: float, default, label: str, prefix: str,
                   high_priority: bool = False):
        if not self._initialized:
            await self._lazy_init()
        loop = asyncio.get_running_loop()
        slots = self._slots
        await slots.acquire(high_priority)
        engine = self._engines.get_nowait()
        cancel = threading.Event()
        try:
            cf = self._executor.submit(self._call, engine, method, args, cancel)
        except BaseException:
            self._engines.put(engine)
            slots.release()
            raise

        def _release(_fut):
            self._engines.put(engine)
            try:
                loop.call_soon_threadsafe(slots.release)
            except RuntimeError:     # event loop уже закрыт
                pass

        cf.add_done_callback(_release)
        try:
            result = await asyncio.wait_for(asyncio.wrap_future(cf), timeout=timeout)
            return default if result is None else result
        except asyncio.TimeoutError:
            cancel.set()
            logger.warning("⚠️ [EnginePool Timeout] %s %s превысил(а) %s сек. Пропуск.", label, prefix, timeout)
            return default
        except asyncio.CancelledError:
            cancel.set()
            raise
        except Exception as e:  # noqa: BLE001 — один битый файл не должен ронять пайплайн
            logger.error("❌ [EnginePool Error] Сбой (%s) %s (%s): %s",
                         label, prefix, type(e).__name__, e, exc_info=True)
            return default

    async def extract_faces(self, img_bytes: bytes, save_dir: str, prefix: str, timeout: float = 30.0) -> list:
        """Все лица на фото. При ошибке или таймауте — [] (как «лиц нет»)."""
        return await self._run("get_faces_from_bytes", (img_bytes, save_dir, prefix),
                               timeout, [], "Обработка фото", prefix, high_priority=False)

    async def extract_faces_checked(self, img_bytes: bytes, save_dir: str, prefix: str,
                                    timeout: float = 30.0):
        """Как extract_faces, но различает исходы: list (в т.ч. [] — лиц нет или файл не
        изображение) или None — таймаут/сбой, фото НЕ проанализировано (повторить позже)."""
        return await self._run("get_faces_from_bytes", (img_bytes, save_dir, prefix),
                               timeout, None, "Обработка фото", prefix, high_priority=False)

    async def extract_search_face(self, image_path: str, save_dir: str, prefix: str, timeout: float = 30.0) -> dict:
        return await self._run("extract_search_face", (image_path, save_dir, prefix),
                               timeout, None, "Поиск эталона", prefix, high_priority=True)

    async def compare_two_faces(self, image_path_1: str, image_path_2: str, save_dir: str, prefix: str, timeout: float = 30.0) -> dict:
        """Сравнение двух лиц 1-на-1 с возвратом кропов, косинусного сходства и вердикта"""
        face1, face2 = await asyncio.gather(
            self.extract_search_face(image_path_1, save_dir, f"{prefix}_1", timeout=timeout),
            self.extract_search_face(image_path_2, save_dir, f"{prefix}_2", timeout=timeout),
        )

        if not face1 or not face2:
            return {
                "status": "error",
                "face1": face1,
                "face2": face2,
                "error": "Обличчя не знайдено на Фото 1" if not face1 else "Обличчя не знайдено на Фото 2"
            }

        emb1 = np.asarray(face1["embedding"], dtype=np.float32)
        emb2 = np.asarray(face2["embedding"], dtype=np.float32)
        raw_cosine = float(np.clip(np.dot(emb1, emb2), -1.0, 1.0))
        cosine_distance = 1.0 - raw_cosine

        raw_pct = round(max(0.0, min(100.0, raw_cosine * 100.0)), 2)

        if raw_cosine >= 0.55:
            verdict = "Висока ймовірність: це ОДНА І ТА САМА людина"
            level = "high"
        elif raw_cosine >= 0.40:
            verdict = "Ймовірний збіг: обличчя дуже схожі (можливо, одна людина в різних ракурсах/віці)"
            level = "medium"
        elif raw_cosine >= 0.28:
            verdict = "Слабка схожість: є спільні риси, але швидше за все це різні люди"
            level = "low"
        else:
            verdict = "Різні люди: збігів не виявлено"
            level = "none"

        return {
            "status": "success",
            "face1": face1,
            "face2": face2,
            "raw_cosine": round(raw_cosine, 4),
            "cosine_distance": round(cosine_distance, 4),
            "similarity_percent": raw_pct,
            "verdict": verdict,
            "level": level
        }

    async def close(self, wait: bool = True):
        """Корректное завершение: дожидается текущих задач и гасит потоки."""
        self._closed = True
        executor, self._executor = self._executor, None
        self._initialized = False
        if executor is not None:
            await asyncio.get_running_loop().run_in_executor(None, lambda: executor.shutdown(wait=wait))


_GLOBAL_ENGINE_POOL = None
_GLOBAL_POOL_LOCK = threading.Lock()


def get_engine_pool() -> FaceEnginePool:
    global _GLOBAL_ENGINE_POOL
    if _GLOBAL_ENGINE_POOL is None:
        with _GLOBAL_POOL_LOCK:
            if _GLOBAL_ENGINE_POOL is None:
                _GLOBAL_ENGINE_POOL = FaceEnginePool()
    return _GLOBAL_ENGINE_POOL
