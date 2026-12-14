#tools/adaface_tool.py
"""
Инструменты для вашей модели AdaFace IR-101 (вход [1,3,112,112], выход [1,512],
веса во внешнем adaface.onnx.data).

  inspect   — проверка модели, скорость на этом CPU, нормирован ли выход,
              эвристика порядка каналов (RGB/BGR) на ваших кропах.
  make-dynamic — экспорт с batch=1 -> динамический батч (лица одного фото
              считаются одним вызовом), с проверкой численной эквивалентности.
  pairs     — проверка на размеченных лицах (labeled/<человек>/*.jpg): AUC,
              TAR/FAR при ваших порогах вердиктов, рекомендуемые пороги,
              сравнение RGB и BGR.
  quantize  — INT8-квантизация (QDQ, per-channel) с калибровкой на ваших кропах
              из database_crops и отчётом: точность против fp32 и скорость.

Примеры:
  python tools/adaface_tool.py inspect  --model adaface.onnx --crops database_crops
  python tools/adaface_tool.py quantize --model adaface.onnx --crops database_crops \\
         --out adaface_int8.onnx

INT8-модель — та же сеть, её векторы в том же пространстве, что и fp32
(cos того же лица ~0.986). Переиндексация существующей fp32-базы НЕ нужна: новые
записи и запросы можно считать в INT8 и искать по старой базе (смешанный режим).
Отчёт quantize проверяет и этот режим. Замер на реальных фото (рамка лица
>= 28 px, как пропускает пайплайн): потерь в найденных совпадениях нет.
Скорость INT8 сильно зависит от CPU: на AVX2 без VNNI (i9-9900K) выигрыш
меньше, чем на AVX-512 VNNI/AMX — поэтому замер делается на целевом сервере.
"""

import argparse
import glob
import os
import random
import statistics
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

import core  # noqa: E402
import face_config as cfg  # noqa: E402


# ----------------------------------------------------------------------------- helpers
def cpu_flags() -> set:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def has_vnni(flags: set) -> bool:
    return bool({"avx512_vnni", "avx_vnni", "amx_int8"} & flags)


def load_crops(directory: str, limit: int, seed: int = 0) -> list:
    """Кропы из database_crops (224x224 BGR) -> 112x112 так же, как в core."""
    files = [f for f in glob.glob(os.path.join(directory, "**", "*.jpg"), recursive=True)]
    if not files:
        raise SystemExit(f"В {directory} нет *.jpg кропов")
    random.Random(seed).shuffle(files)
    out = []
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is None or img.shape[0] < 32:
            continue
        if img.shape[:2] != (core.EMB_SIZE, core.EMB_SIZE):
            img = cv2.resize(img, (core.EMB_SIZE, core.EMB_SIZE))
        out.append(img)
        if len(out) >= limit:
            break
    return out


def session(path: str, threads: int = 1) -> ort.InferenceSession:
    return core._make_session(path, threads, ["CPUExecutionProvider"])


def embed_all(emb: core.AdaFaceEmbedder, faces: list):
    vecs, norms = [], []
    for f in faces:
        v, n = emb.embed_with_norms([f])
        vecs.append(v[0])
        norms.append(n[0])
    return np.vstack(vecs), np.asarray(norms)


def latency_ms(emb: core.AdaFaceEmbedder, face, runs: int = 30) -> float:
    for _ in range(3):
        emb.embed([face])
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        emb.embed([face])
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1000


def throughput(emb: core.AdaFaceEmbedder, face, workers: int, seconds: float = 6.0) -> float:
    """Лиц/с при `workers` параллельных потоках на общей сессии (как в пуле)."""
    stop = time.perf_counter() + seconds
    counts = [0] * workers

    def run(i):
        while time.perf_counter() < stop:
            emb.embed([face])
            counts[i] += 1
    threads = [threading.Thread(target=run, args=(i,)) for i in range(workers)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sum(counts) / (time.perf_counter() - t0)


# ----------------------------------------------------------------------------- inspect
def cmd_inspect(args):
    import onnx
    flags = cpu_flags()
    print(f"CPU: {cfg.PHYSICAL_CORES} физ. / {cfg.LOGICAL_CPUS} логич.; "
          f"AVX2={'avx2' in flags} AVX-512={'avx512f' in flags} VNNI={has_vnni(flags)}")

    m = onnx.load(args.model, load_external_data=False)
    ext = sorted({e.value for init in m.graph.initializer for e in init.external_data
                  if e.key == "location"})
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"Модель: {args.model}; opset {[(o.domain, o.version) for o in m.opset_import]}; "
          f"узлов {len(m.graph.node)}; операции: {dict(sorted(ops.items(), key=lambda x: -x[1]))}")
    for e in ext:
        p = os.path.join(os.path.dirname(os.path.abspath(args.model)), e)
        print(f"Внешние веса: {e} — {'OK, ' + str(os.path.getsize(p) // 2**20) + ' МБ' if os.path.exists(p) else 'НЕ НАЙДЕН'}")

    sess = session(args.model, 1)
    emb = core.AdaFaceEmbedder(sess, swap_rb=cfg.ADAFACE_SWAP_RB)
    i, o = sess.get_inputs()[0], sess.get_outputs()[0]
    print(f"Вход {i.name} {i.shape} {i.type}; выход {o.name} {o.shape}; "
          f"батч: {'динамический' if emb.dynamic_batch else 'фиксирован (=1)'}")

    face = np.random.default_rng(0).integers(0, 255, (112, 112, 3), dtype=np.uint8)
    if args.crops:
        faces = load_crops(args.crops, args.limit)
        face = faces[0]
    lat = latency_ms(emb, face)
    print(f"\nСкорость fp32 (1 поток ORT): {lat:.1f} мс/лицо")
    for w in sorted({cfg.PHYSICAL_CORES, cfg.LOGICAL_CPUS}):
        print(f"  {w:2d} воркеров на общей сессии: {throughput(emb, face, w, args.seconds):.1f} лиц/с")

    if not args.crops:
        print("\n(укажите --crops database_crops для проверки выхода и порядка каналов)")
        return
    print(f"\nКропов для анализа: {len(faces)}")
    res = {}
    for name, swap in (("RGB", True), ("BGR", False)):
        e = core.AdaFaceEmbedder(sess, swap_rb=swap)
        vecs, norms = embed_all(e, faces)
        flipped, _ = embed_all(e, [cv2.flip(f, 1) for f in faces])
        res[name] = (float(np.mean(norms)), float(np.mean(np.sum(vecs * flipped, axis=1))))
    normalized = abs(res["RGB"][0] - 1.0) < 1e-3
    print(f"Выход модели {'уже L2-нормирован' if normalized else 'НЕ нормирован'}")
    current = "RGB" if cfg.ADAFACE_SWAP_RB else "BGR"
    for name, (norm, flip_cos) in res.items():
        mark = " <- текущий" if name == current else ""
        print(f"  {name}: средняя норма {norm:8.3f}, согласованность с зеркалом cos {flip_cos:.4f}{mark}")
    print("Разница норм/зеркальной согласованности между RGB и BGR в несколько процентов "
          "НЕ доказывает правильный порядок каналов (на эталонной RGB-модели эта эвристика "
          "ошибалась). Надёжная проверка: `pairs --labeled ...`.")


# ----------------------------------------------------------------------------- quantize
class _Reader:
    """CalibrationDataReader с поддержкой порций (set_range): ORT вызывает
    collect_data для каждой порции отдельно и сразу сворачивает её в гистограммы."""

    def __init__(self, emb: core.AdaFaceEmbedder, faces: list):
        self.emb = emb
        self.faces = faces
        self.set_range(0, len(faces))

    def __len__(self):
        return len(self.faces)

    def set_range(self, start_index: int, end_index: int):
        self.it = iter(self.faces[start_index:end_index])

    def get_next(self):
        f = next(self.it, None)
        return None if f is None else {self.emb.input_name: self.emb._blob([f])}

    def rewind(self):
        self.set_range(0, len(self.faces))


def cmd_quantize(args):
    import onnx
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    flags = cpu_flags()
    reduce_range = (not has_vnni(flags)) if args.reduce_range == "auto" else args.reduce_range == "on"
    print(f"CPU VNNI: {has_vnni(flags)} -> reduce_range={reduce_range} "
          f"(на AVX2 без VNNI 7-битные веса исключают переполнение u8s8)")

    faces = load_crops(args.crops, args.calib + args.eval, seed=args.seed)
    if len(faces) < args.calib + 50:
        raise SystemExit(f"Мало кропов: {len(faces)} (нужно минимум {args.calib + 50})")
    calib, evalset = faces[:args.calib], faces[args.calib:]
    print(f"Калибровка: {len(calib)} кропов, проверка: {len(evalset)} (разные наборы)")

    fp_sess = session(args.model, 1)
    fp = core.AdaFaceEmbedder(fp_sess, swap_rb=cfg.ADAFACE_SWAP_RB)

    with tempfile.TemporaryDirectory() as tmp:
        pre = os.path.join(tmp, "pre.onnx")
        t0 = time.perf_counter()
        # форма входа статична [1,3,112,112] — хватает обычного onnx shape inference
        # Внешние веса (*.onnx.data) ORT-предобработка теряет: промежуточная модель во временной
        # папке ссылается на .data относительным путём (ORT 1.32). Поэтому сначала — временная
        # однофайловая копия (вес 260 МБ < лимита protobuf 2 ГБ). Исходная модель не меняется.
        single = os.path.join(tmp, "single.onnx")
        onnx.save(onnx.load(args.model), single)
        quant_pre_process(single, pre, skip_symbolic_shape=True)
        m = onnx.load(pre)
        opset = next((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), 0)
        if opset < 13:   # per-channel DequantizeLinear (axis) требует opset >= 13
            from onnx import version_converter
            m = version_converter.convert_version(m, 13)
            onnx.save(m, pre)
            print(f"opset {opset} -> 13 (нужно для per-channel)")
        compute = [n for n in m.graph.node if n.op_type in ("Conv", "Gemm", "MatMul")]
        exclude = []
        if not args.quantize_edges and compute:
            # первый Conv (вход-изображение) и последний Gemm/MatMul (эмбеддинг) — в fp32:
            # стоят <2% времени, а дают основную часть ошибки квантизации
            exclude = [compute[0].name] + [n.name for n in compute[-1:] if n.op_type != "Conv"]
        convs = [n.name for n in compute if n.op_type == "Conv"]
        # смешанная точность: ещё N первых / последних свёрток в fp32
        extra_fp32 = convs[1:1 + args.fp32_head] + (convs[-args.fp32_tail:] if args.fp32_tail else [])
        exclude += [c for c in extra_fp32 if c not in exclude]
        method = {"minmax": CalibrationMethod.MinMax,
                  "percentile": CalibrationMethod.Percentile}[args.method]
        # Калибровка ORT по умолчанию копит активации ВСЕХ кропов в памяти: у IR-101
        # это ~200 МБ на кроп (400 кропов = 80 ГБ -> OOM). Обрабатываем порциями:
        # Порциями через CalibStridedMinMax (работает для любого метода, в т.ч. percentile,
        # который иначе игнорирует CalibMaxIntermediateOutputs).
        chunk = max(1, min(args.calib_chunk, len(calib)))
        calib = calib[:len(calib) // chunk * chunk]        # ORT требует кратность порции
        # (CalibMaxIntermediateOutputs не задаём: при равной порции MinMax очищает
        # данные внутри порции и падает с "No data is collected".)
        extra = {"ActivationSymmetric": False, "WeightSymmetric": True,
                 "CalibStridedMinMax": chunk}
        if args.method == "percentile":
            extra["CalibPercentile"] = args.percentile
        op_types = ["Conv", "Gemm", "MatMul"] + (["Add"] if args.quantize_add else [])
        print(f"Квантизация ({args.method}, per-channel, {', '.join(op_types)}; "
              f"в fp32: {len(exclude)} узл.) ...")
        quantize_static(pre, args.out, _Reader(fp, calib), quant_format=QuantFormat.QDQ,
                        op_types_to_quantize=op_types, per_channel=True, reduce_range=reduce_range,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        nodes_to_exclude=exclude, calibrate_method=method, extra_options=extra)
        print(f"Готово за {time.perf_counter() - t0:.0f} с: {args.out} "
              f"({os.path.getsize(args.out) // 2**20} МБ)")

    q = core.AdaFaceEmbedder(session(args.out, 1), swap_rb=cfg.ADAFACE_SWAP_RB)

    # --- точность
    e_fp, _ = embed_all(fp, evalset)
    e_q, _ = embed_all(q, evalset)
    cos = np.sum(e_fp * e_q, axis=1)
    s_fp, s_q = e_fp @ e_fp.T, e_q @ e_q.T
    np.fill_diagonal(s_fp, -2)
    np.fill_diagonal(s_q, -2)
    # ближайший сосед fp32 остаётся в топ-5 int8 (top-1 строго неустойчив на дублях)
    top5 = np.argsort(-s_q, axis=1)[:, :5]
    nn_top5 = float(np.mean([s_fp[i].argmax() in top5[i] for i in range(len(evalset))]))
    iu = np.triu_indices(len(evalset), 1)
    pf, pq = s_fp[iu], s_q[iu]
    pair_err = np.abs(pf - pq)
    thr = core.FACE_MATCH_THRESHOLD
    zone = pf >= thr - 0.2                       # пары, где решение вообще может измениться
    flips = float(np.mean((pf[zone] >= thr) != (pq[zone] >= thr))) if zone.any() else 0.0
    # смешанный режим: INT8-запрос/новая запись против старой fp32-базы
    s_mix = e_q @ e_fp.T
    pm = s_mix[iu]
    mix_err = np.abs(pf - pm)
    mix_flips = float(np.mean((pf[zone] >= thr) != (pm[zone] >= thr))) if zone.any() else 0.0
    print("\nТочность INT8 против fp32 на отложенных кропах:")
    print(f"  cos(fp32, int8) того же лица: среднее {cos.mean():.4f}, 1-й перцентиль "
          f"{np.percentile(cos, 1):.4f}, минимум {cos.min():.4f}")
    print(f"  ошибка попарного сходства: средняя {pair_err.mean():.4f}, p99 {np.percentile(pair_err, 99):.4f}")
    print(f"  ближайший сосед fp32 в топ-5 int8: {nn_top5 * 100:.1f}%")
    print(f"  смена решения при пороге {thr} (пары со сходством >= {thr - 0.2:.1f}, "
          f"n={int(zone.sum())}): {flips * 100:.2f}%")
    print(f"  смешанный режим (INT8 против старой fp32-базы): ошибка сходства p99 "
          f"{np.percentile(mix_err, 99):.4f}, смена решения {mix_flips * 100:.2f}%")

    # --- скорость
    face = evalset[0]
    lf, lq = latency_ms(fp, face), latency_ms(q, face)
    w = cfg.WORKERS
    tf, tq = throughput(fp, face, w, args.seconds), throughput(q, face, w, args.seconds)
    print("\nСкорость на этом CPU (1 поток ORT на воркер):")
    print(f"  задержка: fp32 {lf:.1f} мс, int8 {lq:.1f} мс  (x{lf / lq:.2f})")
    print(f"  {w} воркеров: fp32 {tf:.1f} лиц/с, int8 {tq:.1f} лиц/с  (x{tq / tf:.2f})")

    # Критерии: сохранение попарных сходств и решений — и в чистом INT8, и в смешанном
    # режиме (INT8-векторы против старых fp32 в той же базе):
    # ошибка сходства p99 должна быть много меньше зазора между порогами вердиктов
    # (0.28 / 0.40 / 0.55), решения при FACE_MATCH_THRESHOLD почти не меняются.
    ok = (np.percentile(pair_err, 99) <= 0.04 and flips <= 0.005 and nn_top5 >= 0.97
          and cos.mean() >= 0.98
          and np.percentile(mix_err, 99) <= 0.04 and mix_flips <= 0.005)
    print("\nВЕРДИКТ:", "точность приемлема" if ok else "потеря точности слишком велика — "
          "дайте больше разнообразных кропов (--calib 1000+), попробуйте "
          "--fp32-head/--fp32-tail (смешанная точность) или оставьте fp32")
    if ok:
        print(f"Включение: FACE_ADAFACE_PATH={os.path.abspath(args.out)}. Переиндексация "
              f"существующей fp32-базы и перестройка индекса НЕ нужны: смешанный режим проверен выше.")
    else:
        sys.exit(2)       # код возврата 2 = вердикт отрицательный, INT8 НЕ включать


# ----------------------------------------------------------------------------- make-dynamic
def cmd_make_dynamic(args):
    """batch=1 -> динамический батч с проверкой эквивалентности."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(args.model)                     # вместе с внешними весами
    for vi in list(m.graph.input) + list(m.graph.output):
        dim0 = vi.type.tensor_type.shape.dim[0]
        dim0.Clear()
        dim0.dim_param = "N"
    del m.graph.value_info[:]                      # статические формы промежуточных тензоров

    inits = {t.name: t for t in m.graph.initializer}
    consts = {n.output[0]: n for n in m.graph.node if n.op_type == "Constant"}

    def patched(arr):
        """[1, ...] -> [0, ...]; None, если менять нечего или нельзя."""
        if arr.ndim != 1 or not arr.size or arr[0] != 1 or (arr[1:] == 0).any():
            return None
        arr = arr.copy()
        arr[0] = 0                                 # 0 = взять размер батча из входа
        return arr

    fixed = 0
    for node in m.graph.node:
        if node.op_type != "Reshape" or len(node.input) < 2:
            continue
        src, done = node.input[1], False
        if src in inits:
            arr = patched(numpy_helper.to_array(inits[src]))
            if arr is not None:
                inits[src].CopyFrom(numpy_helper.from_array(arr, src))
                done = True
        elif src in consts:
            for a in consts[src].attribute:
                if a.name == "value":
                    arr = patched(numpy_helper.to_array(a.t))
                    if arr is not None:
                        a.t.CopyFrom(numpy_helper.from_array(arr, a.t.name))
                        done = True
        if done:
            # экспортёр torch.export ставит allowzero=1: тогда 0 — буквальный ноль.
            # Других нулей в форме нет (проверено), так что allowzero=0 безопасен.
            for a in node.attribute:
                if a.name == "allowzero":
                    a.i = 0
            fixed += 1
    print(f"Вход/выход -> батч N; исправлено Reshape с зашитым батчем: {fixed}")

    out = os.path.abspath(args.out)
    data_name = os.path.basename(out) + ".data"
    if os.path.exists(os.path.join(os.path.dirname(out), data_name)):
        os.remove(os.path.join(os.path.dirname(out), data_name))
    # onnx проверяет существование location относительно ТЕКУЩЕЙ папки, а не папки
    # модели — сохраняем, перейдя в папку назначения.
    cwd = os.getcwd()
    os.chdir(os.path.dirname(out))
    try:
        onnx.save_model(m, out, save_as_external_data=True, all_tensors_to_one_file=True,
                        location=data_name)
    finally:
        os.chdir(cwd)

    # проверка: батч из B лиц новой модели == B прогонов исходной по одному
    ref = core.AdaFaceEmbedder(session(args.model, 1), swap_rb=cfg.ADAFACE_SWAP_RB)
    new = core.AdaFaceEmbedder(session(out, 1), swap_rb=cfg.ADAFACE_SWAP_RB, max_batch=64)
    if args.crops:
        faces = load_crops(args.crops, 8)
    else:
        rng = np.random.default_rng(0)
        faces = [rng.integers(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(8)]
    a = np.vstack([ref._run([f]) for f in faces])
    b = new._run(faces)
    err = float(np.abs(a - b).max() / (np.abs(a).max() + 1e-12))
    cos = float(np.min(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))))
    print(f"Проверка батча {len(faces)}: отн. ошибка {err:.2e}, min cos {cos:.7f}")
    if err > 1e-4 or not new.dynamic_batch:
        os.remove(out)
        os.remove(os.path.join(os.path.dirname(out), data_name))
        raise SystemExit("❌ Модель с динамическим батчем НЕ эквивалентна исходной — файл удалён")
    print(f"✅ Эквивалентна. Сохранено: {out} (+ {data_name}).\n"
          f"   Эмбеддинги те же — переиндексация не нужна. Включение: FACE_ADAFACE_PATH={out}\n"
          f"   Выигрыш проверьте через bench.py (замер: +3..9%).")


# ----------------------------------------------------------------------------- pairs
def _labeled_faces(directory: str, engine_factory):
    """labeled/<человек>/<фото или кроп> -> [(person, face112)]."""
    out, engine = [], None
    for person in sorted(os.listdir(directory)):
        pdir = os.path.join(directory, person)
        if not os.path.isdir(pdir):
            continue
        for f in sorted(os.listdir(pdir)):
            path = os.path.join(pdir, f)
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            if (h, w) in ((core.CROP_SIZE, core.CROP_SIZE), (core.EMB_SIZE, core.EMB_SIZE)):
                face = cv2.resize(img, (core.EMB_SIZE, core.EMB_SIZE)) if h != core.EMB_SIZE else img
            else:   # обычное фото: детекция + выравнивание как в пайплайне
                engine = engine or engine_factory()
                dec = core.decode_image(open(path, "rb").read())
                src, _, kps = engine._largest_face(dec) if dec is not None else (None, None, None)
                if src is None:
                    print(f"  лицо не найдено: {path}")
                    continue
                face = engine._align(src, kps)[1]
            out.append((person, face))
    return out


def _auc(pos, neg):
    allv = np.concatenate([pos, neg])
    ranks = np.empty(allv.size)
    ranks[np.argsort(allv, kind="mergesort")] = np.arange(1, allv.size + 1)
    return (ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size)


def cmd_pairs(args):
    faces = _labeled_faces(args.labeled, lambda: core.FaceEngine(adaface_path=args.model, warmup=False))
    persons = sorted({p for p, _ in faces})
    if len(persons) < 2:
        raise SystemExit("Нужно минимум 2 человека: labeled/<имя>/<фото>.jpg")
    labels = np.array([persons.index(p) for p, _ in faces])
    same = labels[:, None] == labels[None, :]
    iu = np.triu_indices(len(faces), 1)
    n_pos, n_neg = int(same[iu].sum()), int((~same[iu]).sum())
    print(f"Людей: {len(persons)}, лиц: {len(faces)}, пар: {n_pos} своих / {n_neg} чужих")
    if n_pos < 20 or n_neg < 200:
        print("  мало данных: оценки FAR ниже ~1/n_neg недостоверны")

    sess = session(args.model, 1)
    current = "RGB" if cfg.ADAFACE_SWAP_RB else "BGR"
    verdict_thr = (0.55, 0.40, 0.28)
    for name, swap in (("RGB", True), ("BGR", False)):
        vecs, _ = embed_all(core.AdaFaceEmbedder(sess, swap_rb=swap), [f for _, f in faces])
        sims = (vecs @ vecs.T)[iu]
        pos, neg = sims[same[iu]], sims[~same[iu]]
        print(f"\n{name}{' (текущий)' if name == current else ''}: AUC {_auc(pos, neg):.4f}, "
              f"сходство своих {np.median(pos):.3f} (медиана), чужих {np.median(neg):.3f}")
        for t in verdict_thr:
            print(f"  порог {t:.2f}: TAR {np.mean(pos >= t) * 100:6.2f}%  FAR {np.mean(neg >= t) * 100:6.3f}%")
        sugg = [float(np.quantile(neg, 1 - far)) for far in (0.001, 0.01, 0.10)]
        print(f"  пороги по FAR 0.1% / 1% / 10% на ваших данных: "
              f"{sugg[0]:.3f} / {sugg[1]:.3f} / {sugg[2]:.3f} "
              f"(сейчас high/medium/low = {verdict_thr})")
    print("\nПравильный порядок каналов — с заметно большим AUC. Менять его, как и "
          "пороги, — только вместе с переиндексацией базы и на достаточной выборке.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("inspect", help="проверка модели и скорости")
    a.add_argument("--model", default=cfg.ADAFACE_PATH)
    a.add_argument("--crops", help="папка с кропами (database_crops)")
    a.add_argument("--limit", type=int, default=300)
    a.add_argument("--seconds", type=float, default=6.0)
    a.set_defaults(func=cmd_inspect)

    b = sub.add_parser("quantize", help="INT8-квантизация с калибровкой на ваших кропах")
    b.add_argument("--model", default=cfg.ADAFACE_PATH)
    b.add_argument("--crops", required=True, help="папка с кропами (database_crops)")
    b.add_argument("--out", default=os.path.join(ROOT, "adaface_int8.onnx"))
    b.add_argument("--calib", type=int, default=500, help="кропов на калибровку")
    b.add_argument("--eval", type=int, default=500, help="кропов на проверку")
    b.add_argument("--method", choices=["percentile", "minmax"], default="percentile",
                   help="percentile точнее на AdaFace (отсекает редкие выбросы активаций)")
    b.add_argument("--percentile", type=float, default=99.999)
    b.add_argument("--reduce-range", choices=["auto", "on", "off"], default="auto")
    b.add_argument("--quantize-edges", action="store_true", help="квантовать и первый Conv / последний Gemm")
    b.add_argument("--quantize-add", action="store_true", help="квантовать и residual Add")
    b.add_argument("--fp32-head", type=int, default=0, help="оставить в fp32 ещё N первых Conv")
    b.add_argument("--fp32-tail", type=int, default=0, help="оставить в fp32 N последних Conv")
    b.add_argument("--seconds", type=float, default=6.0)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--calib-chunk", type=int, default=8,
                   help="кропов на порцию калибровки (~200 МБ RAM на кроп для IR-101)")
    b.set_defaults(func=cmd_quantize)

    d = sub.add_parser("make-dynamic", help="batch=1 -> динамический батч (с проверкой эквивалентности)")
    d.add_argument("--model", default=cfg.ADAFACE_PATH)
    d.add_argument("--out", default=os.path.join(ROOT, "adaface_dyn.onnx"))
    d.add_argument("--crops", help="кропы для проверки (иначе случайные)")
    d.set_defaults(func=cmd_make_dynamic)

    c = sub.add_parser("pairs", help="проверка на размеченных лицах: AUC, TAR/FAR, пороги, RGB vs BGR")
    c.add_argument("--model", default=cfg.ADAFACE_PATH)
    c.add_argument("--labeled", required=True, help="папка labeled/<человек>/<фото или кроп>")
    c.set_defaults(func=cmd_pairs)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
