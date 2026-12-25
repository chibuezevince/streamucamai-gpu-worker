import time

import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis


class FaceSwapPipeline:
    def __init__(self, models_dir="./models"):
        self.models_dir = models_dir
        self.face_analyzer = None
        self.swapper = None
        self.source_face_embedding = None
        self.background_image = None
        self.initialized = False

    def initialize(self):
        self.face_analyzer = FaceAnalysis(
            name="buffalo_l",
            root=self.models_dir,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.face_analyzer.prepare(ctx_id=0, det_size=(640, 640))

        swapper_path = f"{self.models_dir}/inswapper_128.onnx"
        self.swapper = insightface.model_zoo.get_model(swapper_path)
        self.initialized = True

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
            }

        faces = self.face_analyzer.get(frame)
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
            }

        result = frame.copy()

        if self.background_image is not None:
            result = self._composite_background(frame, faces)

        for face in faces:
            result = self.swapper.get(result, face, self.source_face_embedding, paste_back=True)

        swapped_at = time.monotonic()

        _, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, 85])
        finished_at = time.monotonic()

        return encoded.tobytes(), {
            "decode_ms": round((decoded_at - started_at) * 1000, 1),
            "detect_ms": round((detected_at - decoded_at) * 1000, 1),
            "swap_ms": round((swapped_at - detected_at) * 1000, 1),
            "encode_ms": round((finished_at - swapped_at) * 1000, 1),
            "total_ms": round((finished_at - started_at) * 1000, 1),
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
        self.initialized = False
