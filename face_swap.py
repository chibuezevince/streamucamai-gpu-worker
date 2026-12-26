import ctypes
import json
import logging
import os
import tempfile
import time
import warnings

import cv2
import numpy as np
import onnxruntime as ort
import insightface
from insightface.app import FaceAnalysis
from insightface.app.common import Face

logger = logging.getLogger("face-swap")

CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"
DEVICE_ENV = "STREAMUCAMAI_DEVICE"
VERIFY_ENV = "STREAMUCAMAI_VERIFY_DEVICE"
DEFAULT_DET_SIZE = (640, 640)


class GpuUnavailableError(RuntimeError):
    pass


def requested_device():
    device = os.environ.get(DEVICE_ENV, "cuda").strip().lower()
    return device if device in ("cuda", "cpu") else "cuda"


def verification_enabled():
    return os.environ.get(VERIFY_ENV, "1").strip().lower() not in ("0", "false", "no")


def cuda_provider_config():
    return (CUDA_PROVIDER, {"device_id": int(os.environ.get("STREAMUCAMAI_CUDA_DEVICE_ID", "0"))})


def preload_cuda_runtime():
    """Load the CUDA and cuDNN shared libraries that pip installed under
    site-packages/nvidia/*/lib.

    onnxruntime-gpu[cuda,cudnn] ships those libraries as ordinary pip packages,
    so they are NOT on the system loader path. ONNX Runtime 1.21+ needs this
    explicit preload or the CUDA provider fails to initialise and every session
    silently falls back to CPU. insightface only does this itself when you let
    it choose the providers, and this pipeline passes providers explicitly.
    """
    preload = getattr(ort, "preload_dlls", None)

    if not callable(preload):
        return {"preloaded": False, "reason": "onnxruntime.preload_dlls is unavailable in this build"}

    try:
        preload()
        return {"preloaded": True}
    except Exception as error:
        return {"preloaded": False, "reason": str(error)}


def cuda_identity():
    """Report the CUDA driver and devices. Purely informational: ONNX Runtime
    itself is the authority on whether CUDA works, so this never raises and
    never gates startup."""
    for library_name in ("libcudart.so.12", "libcudart.so", "libcuda.so.1", "libcuda.so"):
        try:
            library = ctypes.CDLL(library_name)
        except OSError:
            continue

        try:
            if library_name.startswith("libcudart"):
                count = ctypes.c_int(0)

                if library.cudaGetDeviceCount(ctypes.byref(count)) != 0:
                    continue

                names = []

                for index in range(count.value):
                    buffer = ctypes.create_string_buffer(256)
                    library.cudaDeviceGetName(buffer, 256, index)
                    names.append(buffer.value.decode("utf-8", "replace"))

                return {"driver": f"loaded via {library_name}", "device_count": count.value, "devices": names}

            if library.cuInit(0) != 0:
                continue

            count = ctypes.c_int(0)

            if library.cuDeviceGetCount(ctypes.byref(count)) != 0:
                continue

            return {"driver": f"loaded via {library_name}", "device_count": count.value, "devices": []}
        except (OSError, AttributeError):
            continue

    try:
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )

        if result.returncode == 0:
            names = [line.strip() for line in result.stdout.splitlines() if line.strip()]

            if names:
                return {"driver": "reported by nvidia-smi", "device_count": len(names), "devices": names}
    except Exception:
        pass

    return {"driver": "not probed successfully", "device_count": None, "devices": []}


def session_providers(session):
    try:
        return list(session.get_providers())
    except Exception:
        return []


def profile_node_providers(model_path, providers, label):
    """Run one real inference under ONNX Runtime profiling and return the
    provider that executed each node.

    session.get_providers() only reports the providers a session was built
    with. ORT silently falls back to CPU kernels for individual unsupported
    nodes, which is exactly the failure this check is for.
    """
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = os.path.join(tempfile.gettempdir(), f"streamucamai-profile-{label}")

    try:
        session = ort.InferenceSession(model_path, sess_options=options, providers=providers)
    except Exception as error:
        raise GpuUnavailableError(f"Could not load {label} ({model_path}) with {providers}: {error}") from error

    feed = {}

    for item in session.get_inputs():
        shape = [dimension if isinstance(dimension, int) and dimension > 0 else 1 for dimension in item.shape]
        dtype = np.float16 if "float16" in item.type else np.float32
        feed[item.name] = np.zeros(shape, dtype=dtype)

    try:
        session.run(None, feed)
    except Exception as error:
        session.end_profiling()
        raise GpuUnavailableError(f"Could not run {label} ({model_path}) on the requested device: {error}") from error

    profile_path = session.end_profiling()

    try:
        with open(profile_path, "r", encoding="utf-8") as handle:
            entries = json.load(handle)
    finally:
        try:
            os.remove(profile_path)
        except OSError:
            pass

    providers_per_node = {}

    for entry in entries:
        if entry.get("cat") != "Node" or not str(entry.get("name", "")).endswith("_kernel_time"):
            continue

        provider = entry.get("args", {}).get("provider", "unknown")
        providers_per_node[entry.get("name", "")] = provider

    if not providers_per_node:
        raise GpuUnavailableError(f"Profiling captured no node executions for {label}; cannot prove device usage")

    return providers_per_node


def assert_cuda_session_available(model_path, label):
    """Create a session with the CUDA provider and confirm it really took effect.

    When the CUDA shared libraries cannot be loaded, ONNX Runtime does not
    raise: it logs a warning and quietly builds a CPU-only session. Checking
    get_providers() here turns that silent fallback into an immediate, explicit
    error, and the ONNX Runtime warning naming the missing library is printed
    to the worker log at the same time.
    """
    if CUDA_PROVIDER not in ort.get_available_providers():
        raise GpuUnavailableError(
            f"ONNX Runtime {ort.__version__} was built without {CUDA_PROVIDER}; "
            f"available providers: {ort.get_available_providers()}"
        )

    try:
        session = ort.InferenceSession(model_path, providers=[cuda_provider_config(), CPU_PROVIDER])
    except Exception as error:
        raise GpuUnavailableError(
            f"ONNX Runtime could not open {label} with {CUDA_PROVIDER}: {error}. "
            f"Library preload: {preload_cuda_runtime()}. "
            f"Loader path: {os.environ.get('LD_LIBRARY_PATH', '<unset>')}"
        ) from error

    active = session_providers(session)

    if CUDA_PROVIDER not in active:
        raise GpuUnavailableError(
            f"ONNX Runtime opened {label} but {CUDA_PROVIDER} did not initialise, so it is using {active}. "
            f"This means the CUDA/cuDNN shared libraries could not be loaded. "
            f"Library preload: {preload_cuda_runtime()}. "
            f"Loader path: {os.environ.get('LD_LIBRARY_PATH', '<unset>')}. "
            f"Check the preceding ONNX Runtime log lines for the missing library name."
        )

    logger.info("%s session created with providers %s", label, active)
    return session


def verify_model_on_cuda(model_path, label):
    """Prove that this model really executes on CUDA by running it once and
    reading which provider executed each node.

    ONNX Runtime keeps a CPU provider available for a handful of trivial shape
    and bookkeeping ops even in a healthy CUDA session, so the requirement is
    that real compute ran on CUDA, not that every single node did. Failure
    means zero CUDA nodes, or that the CUDA provider could not be loaded at all.
    """
    if CUDA_PROVIDER not in ort.get_available_providers():
        raise GpuUnavailableError(
            f"ONNX Runtime {ort.__version__} was built without {CUDA_PROVIDER}; "
            f"available providers: {ort.get_available_providers()}"
        )

    nodes = profile_node_providers(model_path, [cuda_provider_config(), CPU_PROVIDER], label)
    counts = {}

    for provider in nodes.values():
        counts[provider] = counts.get(provider, 0) + 1

    cuda_nodes = counts.get(CUDA_PROVIDER, 0)

    if cuda_nodes == 0:
        raise GpuUnavailableError(
            f"{label} ran no nodes on {CUDA_PROVIDER}; provider node counts: {counts}. "
            f"ONNX Runtime {ort.__version__} offers {ort.get_available_providers()} but could not use CUDA, "
            f"which usually means the CUDA/cuDNN shared libraries were not loadable. "
            f"Library preload: {preload_cuda_runtime()}. "
            f"Loader path: {os.environ.get('LD_LIBRARY_PATH', '<unset>')}"
        )

    logger.info(
        "%s: %d of %d nodes executed on %s (others: %s)",
        label, cuda_nodes, len(nodes), CUDA_PROVIDER,
        {provider: count for provider, count in counts.items() if provider != CUDA_PROVIDER} or "none",
    )
    return {"label": label, "nodes": len(nodes), "cuda_nodes": cuda_nodes, "counts": counts}


class FaceSwapPipeline:
    def __init__(self, models_dir="./models", device=None, verify=None, det_size=DEFAULT_DET_SIZE):
        self.models_dir = models_dir
        self.device = device or requested_device()
        self.verify = verification_enabled() if verify is None else bool(verify)
        self.det_size = tuple(det_size)
        self.face_analyzer = None
        self.swapper = None
        self.source_face_embedding = None
        self.background_image = None
        self.initialized = False
        self.execution_report = None
        self.verification_results = None

    def initialize(self):
        self.runtime_preload = preload_cuda_runtime()
        logger.info("CUDA library preload: %s", self.runtime_preload)

        logger.info(
            "Runtime: onnxruntime=%s available_providers=%s cuda=%s requested_device=%s det_size=%s",
            ort.__version__, ort.get_available_providers(), cuda_identity(), self.device, self.det_size,
        )

        if self.device == "cuda":
            self._initialize_cuda()
        else:
            self._initialize_cpu()

        self.execution_report = self._build_report()
        self.initialized = True
        return self.execution_report

    def _providers(self):
        return [cuda_provider_config()] if self.device == "cuda" else [CPU_PROVIDER]

    def _initialize_cuda(self):
        providers = self._providers()

        # Fail fast with ONNX Runtime's own reason if the CUDA provider cannot
        # initialise, instead of discovering it later as a CPU node count.
        detector = self._detector_model_path()
        assert_cuda_session_available(detector, "face detector")

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.face_analyzer = FaceAnalysis(name="buffalo_l", root=self.models_dir, providers=providers)
                self.face_analyzer.prepare(ctx_id=0, det_size=self.det_size)
        except Exception as error:
            self.face_analyzer = None
            raise GpuUnavailableError(f"Face analysis could not be initialized on CUDA: {error}") from error

        try:
            swapper = insightface.model_zoo.get_model(self._swapper_model_path(), providers=providers)
        except Exception as error:
            raise GpuUnavailableError(f"Face swapper could not be initialized on CUDA: {error}") from error

        if swapper is None:
            raise GpuUnavailableError(f"Face swapper model at {self._swapper_model_path()} was not recognized")

        self.swapper = swapper

        if self.verify:
            self._verify_every_model_on_cuda()

    def _initialize_cpu(self):
        logger.warning(
            "Running on CPU because %s=cpu was requested; this is far slower than the GPU pipeline",
            DEVICE_ENV,
        )
        self.face_analyzer = FaceAnalysis(name="buffalo_l", root=self.models_dir, providers=[CPU_PROVIDER])
        self.face_analyzer.prepare(ctx_id=-1, det_size=self.det_size)

        swapper = insightface.model_zoo.get_model(self._swapper_model_path(), providers=[CPU_PROVIDER])

        if swapper is None:
            raise RuntimeError(f"Face swapper model at {self._swapper_model_path()} was not recognized")

        self.swapper = swapper

    def _verify_every_model_on_cuda(self):
        results = []

        for taskname, model in sorted(self._analyzer_models().items()):
            model_file = getattr(model, "model_file", None)

            if not model_file:
                raise GpuUnavailableError(f"Face analysis model {taskname} exposes no model file to verify")

            results.append(verify_model_on_cuda(model_file, f"face analysis '{taskname}'"))

        results.append(verify_model_on_cuda(self._swapper_model_path(), "face swapper"))

        total_nodes = sum(result["nodes"] for result in results)
        cuda_nodes = sum(result["cuda_nodes"] for result in results)
        logger.info(
            "Verified real GPU execution: %d of %d nodes across %d models ran on %s",
            cuda_nodes, total_nodes, len(results), CUDA_PROVIDER,
        )
        self.verification_results = results

    def _analyzer_models(self):
        models = dict(self.face_analyzer.models)
        detector = self.face_analyzer.det_model

        if detector is not None:
            models.setdefault("detection", detector)

        return models

    def _swapper_model_path(self):
        return os.path.join(self.models_dir, "inswapper_128.onnx")

    def _detector_model_path(self):
        detector = getattr(self.face_analyzer, "det_model", None) if self.face_analyzer is not None else None
        model_file = getattr(detector, "model_file", None)

        if model_file:
            return model_file

        # insightface stores buffalo_l under <root>/models/buffalo_l and, in
        # newer layouts, in a detection/ subdirectory inside it.
        candidates = [
            os.path.join(self.models_dir, "models", "buffalo_l", "detection"),
            os.path.join(self.models_dir, "models", "buffalo_l"),
            os.path.join(self.models_dir, "buffalo_l", "detection"),
            os.path.join(self.models_dir, "buffalo_l"),
            os.path.expanduser("~/.insightface/models/buffalo_l/detection"),
            os.path.expanduser("~/.insightface/models/buffalo_l"),
        ]

        for directory in candidates:
            if not os.path.isdir(directory):
                continue

            for name in sorted(os.listdir(directory)):
                path = os.path.join(directory, name)

                if name.endswith(".onnx") and "det" in name and os.path.isfile(path):
                    return path

        raise GpuUnavailableError(
            f"Could not locate the buffalo_l face detector model file under {self.models_dir}; "
            f"looked in: {candidates}"
        )

    def _build_report(self):
        expected = CUDA_PROVIDER if self.device == "cuda" else CPU_PROVIDER
        analyzer = {}

        for taskname, model in sorted(self._analyzer_models().items()):
            analyzer[taskname] = {
                "providers": session_providers(getattr(model, "session", None)),
                "model_file": getattr(model, "model_file", None),
            }

        swapper = session_providers(getattr(self.swapper, "session", None))
        wrong = {
            name: info["providers"]
            for name, info in analyzer.items()
            if expected not in info["providers"]
        }

        if expected not in swapper:
            wrong["swapper"] = swapper

        report = {
            "requested_device": self.device,
            "onnxruntime": ort.__version__,
            "available_providers": ort.get_available_providers(),
            "cuda": cuda_identity(),
            "det_size": list(self.det_size),
            "verified_with_inference": bool(self.verify and self.device == "cuda"),
            "verification": self.verification_results,
            "analyzer": analyzer,
            "swapper": swapper,
        }

        logger.info("Face analysis execution providers: %s", {name: info["providers"] for name, info in analyzer.items()})
        logger.info("Face swapper execution providers: %s", swapper)

        if wrong:
            raise GpuUnavailableError(f"Models not executing on {expected}: {wrong}")

        logger.info("All models confirmed on %s", expected)
        return report

    def _detect_faces_for_swap(self, frame):
        """Detect faces with only what the swapper actually needs.

        InSwapper.get() reads target_face.kps (five 2D points) and the bbox for
        compositing. SCRFD returns both from detection alone. FaceAnalysis.get()
        additionally runs ArcFace recognition (a ResNet-50), 106-point and
        68-point landmark models and genderage on every face, every frame, none
        of which the swap uses. The source embedding is computed once in
        set_face(), so per-frame recognition is wasted GPU time.

        That was ~60-90ms per frame of the 101ms baseline measured live. This
        path skips it and falls back to the full analysis if a detection comes
        back without landmarks.
        """
        detector = self.face_analyzer.det_model

        try:
            bboxes, kpss = detector.detect(frame, max_num=0, metric="default")
        except Exception:
            logger.exception("Fast detection failed; falling back to full face analysis")
            return self.face_analyzer.get(frame)

        if bboxes is None or len(bboxes) == 0:
            return []

        if kpss is None or len(kpss) != len(bboxes):
            return self.face_analyzer.get(frame)

        faces = []

        for index in range(len(bboxes)):
            if kpss[index] is None:
                continue

            face = Face(bbox=bboxes[index, 0:4], kps=kpss[index], det_score=float(bboxes[index, 4]))
            faces.append(face)

        return faces

    def _swap_face_in_region(self, image, target_face, source_face):
        """Swap inside a small crop around the face instead of the whole frame.

        insightface's INSwapper.get() warps the 128x128 result, the mask and the
        difference map back into the FULL frame, then erodes, dilates and
        Gaussian blurs at full frame resolution. At 1280x720 that is tens of
        milliseconds of CPU work per frame, which is why swap_ms measured 66ms
        for a model that is a 128x128 network on a 4090.

        Running the same insightface call on a padded crop produces the same
        pixels around the face, at a fraction of the cost, and the crop is
        pasted back where it came from.
        """
        try:
            height, width = image.shape[:2]
            bbox = np.asarray(target_face.bbox, dtype=np.int32)
            face_width = max(1, int(bbox[2] - bbox[0]))
            face_height = max(1, int(bbox[3] - bbox[1]))
            pad_x = int(face_width * 0.6) + 8
            pad_y = int(face_height * 0.6) + 8

            x1 = max(0, int(bbox[0]) - pad_x)
            y1 = max(0, int(bbox[1]) - pad_y)
            x2 = min(width, int(bbox[2]) + pad_x)
            y2 = min(height, int(bbox[3]) + pad_y)

            if x2 - x1 < 32 or y2 - y1 < 32:
                return self.swapper.get(image, target_face, source_face, paste_back=True)

            region = image[y1:y2, x1:x2]

            local_bbox = np.array(
                [bbox[0] - x1, bbox[1] - y1, bbox[2] - x1, bbox[3] - y1],
                dtype=np.float32,
            )
            offset = np.array([x1, y1], dtype=np.float32)
            local_kps = np.asarray(target_face.kps, dtype=np.float32) - offset

            local_face = Face(bbox=local_bbox, kps=local_kps, det_score=float(getattr(target_face, "det_score", 1.0)))
            swapped_region = self.swapper.get(region, local_face, source_face, paste_back=True)

            result = image.copy()
            result[y1:y2, x1:x2] = swapped_region
            return result
        except Exception:
            logger.exception("Region swap failed; falling back to a full frame swap")
            return self.swapper.get(image, target_face, source_face, paste_back=True)

    def set_face(self, face_image_bytes):
        image_array = np.frombuffer(face_image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError("Could not decode face image")

        faces = self.face_analyzer.get(image)

        if len(faces) == 0:
            raise ValueError("No face detected in the uploaded image")

        if len(faces) > 1:
            raise ValueError("Multiple faces detected. Only one face per image is allowed")

        self.source_face_embedding = faces[0]
        return True

    def set_background(self, background_image_bytes):
        image_array = np.frombuffer(background_image_bytes, dtype=np.uint8)
        background = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if background is None:
            raise ValueError("Could not decode background image")

        self.background_image = background
        return True

    def clear_background(self):
        self.background_image = None

    def process_frame(self, frame_bytes):
        image, _ = self.process_frame_timed(frame_bytes)

        return image

    def process_frame_timed(self, frame_bytes):
        if not self.initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        if self.source_face_embedding is None:
            raise RuntimeError("No face model set. Call set_face() first.")

        started_at = time.monotonic()

        image_array = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        decoded_at = time.monotonic()

        if frame is None:
            finished_at = time.monotonic()

            return frame_bytes, {
                "decode_ms": round((decoded_at - started_at) * 1000, 1),
                "detect_ms": 0.0,
                "swap_ms": 0.0,
                "encode_ms": 0.0,
                "total_ms": round((finished_at - started_at) * 1000, 1),
                "faces": 0,
            }

        faces = self._detect_faces_for_swap(frame)
        detected_at = time.monotonic()

        if len(faces) == 0:
            _, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            finished_at = time.monotonic()

            return encoded.tobytes(), {
                "decode_ms": round((decoded_at - started_at) * 1000, 1),
                "detect_ms": round((detected_at - decoded_at) * 1000, 1),
                "swap_ms": 0.0,
                "encode_ms": round((finished_at - detected_at) * 1000, 1),
                "total_ms": round((finished_at - started_at) * 1000, 1),
                "faces": 0,
            }

        result = frame.copy()

        if self.background_image is not None:
            result = self._composite_background(frame, faces)

        swapped_faces = 0

        for face in faces:
            # A single unswappable face must never take the stream down. Keep
            # the frame as it is for that face and carry on serving.
            try:
                result = self._swap_face_in_region(result, face, self.source_face_embedding)
                swapped_faces += 1
            except Exception:
                logger.exception("Face swap failed for one face; continuing with the original frame")

        swapped_at = time.monotonic()

        _, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, 85])
        finished_at = time.monotonic()

        return encoded.tobytes(), {
            "decode_ms": round((decoded_at - started_at) * 1000, 1),
            "detect_ms": round((detected_at - decoded_at) * 1000, 1),
            "swap_ms": round((swapped_at - detected_at) * 1000, 1),
            "encode_ms": round((finished_at - swapped_at) * 1000, 1),
            "total_ms": round((finished_at - started_at) * 1000, 1),
            "faces": swapped_faces,
        }

    def _composite_background(self, frame, faces):
        height, width = frame.shape[:2]
        background = cv2.resize(self.background_image, (width, height))

        mask = np.zeros((height, width), dtype=np.uint8)

        for face in faces:
            bbox = face.bbox.astype(int)
            x1 = max(0, bbox[0] - 40)
            y1 = max(0, bbox[1] - 60)
            x2 = min(width, bbox[2] + 40)
            y2 = min(height, bbox[3] + 120)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

        mask = cv2.GaussianBlur(mask, (51, 51), 0)
        mask_float = mask.astype(np.float32) / 255.0
        mask_3d = np.stack([mask_float] * 3, axis=-1)

        result = (background * (1 - mask_3d) + frame * mask_3d).astype(np.uint8)
        return result

    def release(self):
        self.face_analyzer = None
        self.swapper = None
        self.source_face_embedding = None
        self.background_image = None
        self.execution_report = None
        self.initialized = False
