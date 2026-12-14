#core.py

import os
import math
import logging
import threading
import concurrent.futures
import multiprocessing
import asyncio
import hashlib
import time

# Оптимизация для CPU
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

# Глушим логи
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_OPENCL_RUNTIME"] = ""
os.environ["OPENCV_OPENCL_DEVICE"] = "disabled"

import cv2
import numpy as np
import warnings
from insightface.app import FaceAnalysis
from insightface.app.common import Face
from insightface.utils import face_align
from numpy.linalg import norm
import onnxruntime as ort

# Отключаем потоки OpenCV
cv2.setNumThreads(0)

# Пул процессов — только для тяжелых CPU-операций (кластеризация/пересечение)
MATH_POOL = concurrent.futures.ProcessPoolExecutor(max_workers=2)

# Семафор для оптимального распределения CPU-анализа
_cpu_analysis_sem = asyncio.Semaphore(4)

# --- КОНСТАНТЫ НАСТРОЕК ---
FACE_MIN_SIZE = 28
FACE_MIN_BLUR = 35.0
FACE_MATCH_THRESHOLD = 0.4

class FaceEngine:
    def __init__(self):
        warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")
        print("⏳ Инициализация FaceEngine (Detection: SCRFD, Recognition: AdaFace ONNX)...")

        # Мьютекс для защиты внутренних C++ структур InsightFace и ONNX от гонок потоков
        self._lock = threading.Lock()

        # --- ОПТИМИЗАЦИЯ ONNX ДЛЯ МНОГОПОТОЧНОСТИ ---
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.enable_cpu_mem_arena = False
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # --------------------------------

        self.detector = FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider'],
            allowed_modules=['detection', 'genderage']
        )
        self.detector.prepare(ctx_id=0, det_size=(320, 320), det_thresh=0.6)

        adaface_path = "adaface.onnx"
        if not os.path.exists(adaface_path):
            raise FileNotFoundError(f"❌ Файл {adaface_path} не найден! Убедись, что он лежит рядом с core.py")

        self.adaface_session = ort.InferenceSession(
            adaface_path,
            sess_options=sess_options,
            providers=['CPUExecutionProvider']
        )
        self.input_name = self.adaface_session.get_inputs()[0].name
        self.output_name = self.adaface_session.get_outputs()[0].name

    def _get_adaface_embedding(self, face_img_112):
        """Получение эмбеддинга через AdaFace с оптимизацией"""
        aligned_rgb = cv2.cvtColor(face_img_112, cv2.COLOR_BGR2RGB)
        blob = np.transpose(aligned_rgb, (2, 0, 1)).astype(np.float32)
        blob = np.expand_dims(blob, axis=0)
        blob = (blob / 127.5) - 1.0

        net_out = self.adaface_session.run([self.output_name], {self.input_name: blob})[0]
        embedding = net_out[0]
        # Нормализация с защитой от деления на ноль
        emb_norm = norm(embedding)
        if emb_norm > 0:
            return embedding / emb_norm
        return embedding

    def get_faces_from_bytes(self, img_bytes: bytes, save_dir: str, prefix: str):
        """Извлечение лиц из байтов изображения с оптимизацией и input_size=(320, 320)"""
        if not img_bytes:
            return []

        # Быстрая проверка на GIF и HTML
        if img_bytes.startswith(b'GIF') or img_bytes.startswith(b'<') or b'html' in img_bytes[:20].lower():
            return []

        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            return []

        # Сжимаем гигантские фото (4K/8K со смартфонов), чтобы не перегружать память
        h, w = img.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1280:
            scale = 1280.0 / max_dim
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        results = []

        with self._lock:
            # КРИТИЧЕСКИ ВАЖНО: input_size=(320, 320) заставляет SCRFD работать за 15 мс вместо 25 секунд
            bboxes, kpss = self.detector.models['detection'].detect(
                img,
                input_size=(320, 320),
                max_num=0,
                metric='default'
            )
            if bboxes is None or bboxes.shape[0] == 0:
                return []

            # Предварительная фильтрация по размеру
            valid_indices = []
            for i in range(bboxes.shape[0]):
                bbox = bboxes[i, 0:4]
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                if width >= FACE_MIN_SIZE and height >= FACE_MIN_SIZE:
                    valid_indices.append(i)

            if not valid_indices:
                return []

            # Пакетная обработка лиц
            for i in valid_indices:
                bbox = bboxes[i, 0:4]
                det_score = bboxes[i, 4]
                kps = kpss[i] if kpss is not None else None

                face = Face(bbox=bbox, kps=kps, det_score=det_score)
                face_img_high_res = face_align.norm_crop(img, landmark=face.kps, image_size=224)
                face_img_small = cv2.resize(face_img_high_res, (112, 112))

                # Проверка на размытие
                blur_score = cv2.Laplacian(face_img_small, cv2.CV_64F).var()
                if blur_score < FACE_MIN_BLUR:
                    continue

                capped_blur = min(blur_score, FACE_MIN_BLUR * 10.0)

                # Получение эмбеддинга
                embedding = self._get_adaface_embedding(face_img_small)
                quality = (width * height) * face.det_score * capped_blur

                crop_filename = f"{prefix}_face_{i}.jpg"

                # Шардинг директории
                name_hash = hashlib.md5(crop_filename.encode('utf-8')).hexdigest()
                shard_dir = os.path.join(save_dir, name_hash[:2], name_hash[2:4])
                os.makedirs(shard_dir, exist_ok=True)
                crop_path = os.path.join(shard_dir, crop_filename)

                # Сохранение с высоким качеством
                success = cv2.imwrite(crop_path, face_img_high_res, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if not success:
                    logging.error(f"❌ Ошибка сохранения кропа: {crop_path}")
                    continue

                results.append({
                    "embedding": embedding.tolist(),
                    "quality": float(quality),
                    "crop_path": crop_path
                })

        return results

    def extract_search_face(self, image_path, save_dir, prefix):
        """Извлечение лица для поиска с оптимизацией"""
        img = cv2.imread(image_path)
        if img is None:
            return None

        # Пробуем улучшить качество для темных фото
        faces = self.detector.get(img)
        if not faces:
            try:
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                cl = clahe.apply(l)
                limg = cv2.merge((cl, a, b))
                img_clahe = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
                faces = self.detector.get(img_clahe)
                if faces:
                    img = img_clahe
            except:
                pass

        if not faces:
            return None

        # Берем самое большое лицо
        largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

        face_img_high_res = face_align.norm_crop(img, landmark=largest_face.kps, image_size=224)
        face_img_small = cv2.resize(face_img_high_res, (112, 112))

        embedding = self._get_adaface_embedding(face_img_small)

        crop_filename = f"{prefix}_search_crop.jpg"

        # Шардинг директории
        name_hash = hashlib.md5(crop_filename.encode('utf-8')).hexdigest()
        shard_dir = os.path.join(save_dir, name_hash[:2], name_hash[2:4])
        os.makedirs(shard_dir, exist_ok=True)
        crop_path = os.path.join(shard_dir, crop_filename)

        success = cv2.imwrite(crop_path, face_img_high_res, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not success:
            logging.error(f"❌ Ошибка сохранения эталона поиска: {crop_path}")
            return None

        return {"embedding": embedding.tolist(), "crop_path": crop_path}

    @staticmethod
    def _cluster_contacts_cpu(companions: list, cluster_threshold: float):
        """Векторизованная кластеризация контактов (NumPy BLAS)"""
        if not companions:
            return []

        # Если передан порог дистанции (например, 0.29), переводим в порог косинусного сходства
        min_sim = (1.0 - cluster_threshold) if cluster_threshold < 0.40 else cluster_threshold
        min_sim = max(0.45, min(0.75, min_sim))

        embeddings = []
        valid_companions = []
        for c in companions:
            raw_emb = c.get('embedding')
            if raw_emb is None:
                continue
            if hasattr(raw_emb, 'to_numpy'):
                vec = raw_emb.to_numpy().astype(np.float32)
            else:
                vec = np.asarray(raw_emb, dtype=np.float32)
            norm_val = np.linalg.norm(vec)
            if norm_val > 0:
                vec = vec / norm_val
            embeddings.append(vec)
            c_copy = dict(c)
            c_copy['embedding_np'] = vec
            valid_companions.append(c_copy)

        if not valid_companions:
            return []

        emb_matrix = np.vstack(embeddings)
        clusters_indices = []
        cluster_centers = []

        for idx, emb in enumerate(emb_matrix):
            if not cluster_centers:
                clusters_indices.append([idx])
                cluster_centers.append(emb)
                continue

            centers_matrix = np.vstack(cluster_centers)
            sims = np.dot(centers_matrix, emb)
            best_cluster_idx = int(np.argmax(sims))

            if sims[best_cluster_idx] >= min_sim:
                clusters_indices[best_cluster_idx].append(idx)
            else:
                clusters_indices.append([idx])
                cluster_centers.append(emb)

        clusters = []
        for c_idx in clusters_indices:
            cluster_items = []
            for i in c_idx:
                item = valid_companions[i]
                item['embedding'] = item.pop('embedding_np').tolist()
                cluster_items.append(item)
            clusters.append(cluster_items)

        clusters.sort(key=lambda c: (len(set(f.get('page_url') for f in c)), len(c)), reverse=True)
        return clusters

    @staticmethod
    def _intersect_clusters_cpu(clusters_a: list, clusters_b: list, threshold: float):
        """Векторизованное пересечение кластеров через матричное умножение (M, 512) @ (512, N)"""
        if not clusters_a or not clusters_b:
            return []

        min_sim = (1.0 - threshold) if threshold < 0.40 else threshold
        min_sim = max(0.45, min(0.75, min_sim))

        centers_a = np.array([c[0]['embedding'] for c in clusters_a], dtype=np.float32)
        centers_b = np.array([c[0]['embedding'] for c in clusters_b], dtype=np.float32)

        sim_matrix = np.dot(centers_a, centers_b.T)

        mutual_clusters = []
        used_b = set()

        for idx_a in range(len(clusters_a)):
            best_idx_b = int(np.argmax(sim_matrix[idx_a]))
            best_sim = float(sim_matrix[idx_a, best_idx_b])

            if best_sim < min_sim or best_idx_b in used_b:
                continue

            used_b.add(best_idx_b)
            cluster_a = clusters_a[idx_a]
            cluster_b = clusters_b[best_idx_b]

            combined_cluster = cluster_a + cluster_b
            seen_ids = set()
            unique_cluster = []
            for face in combined_cluster:
                if face['id'] not in seen_ids:
                    unique_cluster.append(face)
                    seen_ids.add(face['id'])

            mutual_clusters.append({
                "contact_faces": unique_cluster,
                "cluster_a": cluster_a,
                "cluster_b": cluster_b,
                "similarity": round(best_sim * 100, 1)
            })

        return mutual_clusters

class FaceEnginePool:
    def __init__(self, pool_size: int = 4):
        self.pool_size = pool_size
        self._queue = None
        self._initialized = False
        self._init_lock = asyncio.Lock()

    async def _lazy_init(self):
        async with self._init_lock:
            if self._initialized:
                return
            loop = asyncio.get_running_loop()
            self._queue = asyncio.Queue()
            logging.info(f"⏳ [EnginePool] Инициализация пула из {self.pool_size} движков под i9-9900K...")
            for i in range(self.pool_size):
                engine = await loop.run_in_executor(None, FaceEngine)
                await self._queue.put(engine)
                logging.info(f"✅ [EnginePool] Движок #{i+1}/{self.pool_size} загружен в память.")
            self._initialized = True

    async def extract_faces(self, img_bytes: bytes, save_dir: str, prefix: str, timeout: float = 30.0) -> list:
        if not self._initialized:
            await self._lazy_init()

        engine = await self._queue.get()
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(None, engine.get_faces_from_bytes, img_bytes, save_dir, prefix),
                timeout=timeout
            )
        except asyncio.TimeoutError:
            logging.warning(f"⚠️ [EnginePool Timeout] Обработка фото {prefix} превысила {timeout} сек. Пропуск.")
            return []
        except Exception as e:
            logging.error(f"❌ [EnginePool Error] Сбой обработки {prefix}: {e}", exc_info=True)
            return []
        finally:
            self._queue.put_nowait(engine)

    async def extract_search_face(self, image_path: str, save_dir: str, prefix: str, timeout: float = 30.0) -> dict:
        if not self._initialized:
            await self._lazy_init()

        engine = await self._queue.get()
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(None, engine.extract_search_face, image_path, save_dir, prefix),
                timeout=timeout
            )
        except asyncio.TimeoutError:
            logging.warning(f"⚠️ [EnginePool Timeout] Поиск эталона {prefix} превысил {timeout} сек. Пропуск.")
            return None
        except Exception as e:
            logging.error(f"❌ [EnginePool Error] Сбой поиска эталона {prefix}: {e}", exc_info=True)
            return None
        finally:
            self._queue.put_nowait(engine)

    async def compare_two_faces(self, image_path_1: str, image_path_2: str, save_dir: str, prefix: str, timeout: float = 30.0) -> dict:
        """Сравнение двух лиц 1-на-1 с возвратом кропов, косинусного сходства и вердикта"""
        face1 = await self.extract_search_face(image_path_1, save_dir, f"{prefix}_1", timeout=timeout)
        face2 = await self.extract_search_face(image_path_2, save_dir, f"{prefix}_2", timeout=timeout)

        if not face1 or not face2:
            return {
                "status": "error",
                "face1": face1,
                "face2": face2,
                "error": "Обличчя не знайдено на Фото 1" if not face1 else "Обличчя не знайдено на Фото 2"
            }

        emb1 = np.asarray(face1["embedding"], dtype=np.float32)
        emb2 = np.asarray(face2["embedding"], dtype=np.float32)
        raw_cosine = float(np.dot(emb1, emb2))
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


_GLOBAL_ENGINE_POOL = None

def get_engine_pool() -> FaceEnginePool:
    global _GLOBAL_ENGINE_POOL
    if _GLOBAL_ENGINE_POOL is None:
        _GLOBAL_ENGINE_POOL = FaceEnginePool(pool_size=4)
    return _GLOBAL_ENGINE_POOL

