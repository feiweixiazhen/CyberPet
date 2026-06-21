import pathlib

content = r'''from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from .config import VisionConfig, YoloConfig, HailoConfig
import numpy as np
from .events import Detection


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: object) -> list[Detection]:
        raise NotImplementedError


class HOGPersonDetector(Detector):
    def __init__(self) -> None:
        import cv2
        self._cv2 = cv2
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: object) -> list[Detection]:
        boxes, weights = self._hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
        detections = []
        for (x, y, width, height), weight in zip(boxes, weights):
            detections.append(Detection(label="person", confidence=float(weight), bbox=(int(x), int(y), int(width), int(height))))
        return detections


class NullDetector(Detector):
    def detect(self, frame: object) -> list[Detection]:
        return []


class YoloDetector(Detector):
    def __init__(self, config: YoloConfig) -> None:
        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"YOLO model path does not exist: {model_path}. Train/export a model first, or set detector to hog/none.")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("The ultralytics package is required for detector=yolo. Install with: pip install ultralytics") from exc
        self._model = YOLO(str(model_path))
        self._confidence_threshold = config.confidence_threshold
        self._allowed_classes = set(config.classes)

    def detect(self, frame: object) -> list[Detection]:
        results = self._model.predict(frame, conf=self._confidence_threshold, verbose=False)
        detections = []
        for result in results:
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = str(names.get(class_id, class_id))
                if self._allowed_classes and label not in self._allowed_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                detections.append(Detection(label=label, confidence=confidence, bbox=(int(x1), int(y1), int(max(0, x2 - x1)), int(max(0, y2 - y1)))))
        return detections


class HailoYoloDetector(Detector):
    """Hailo-accelerated YOLO detector using InferModel API (matches rpicam-apps C++ pattern).
    
    Architecture:
      VDevice -> create_infer_model -> set NMS thresholds -> configure()
      -> create_bindings (reused) -> set_input_buffer -> wait_for_async_ready
      -> run_async + job.wait -> get_buffer -> _postprocess_flat
    """

    def __init__(self, config):
        self.config = config
        self._labels = self._load_labels(config.labels_path)
        self._num_classes = len(self._labels)
        self._vdevice = None
        self._infer_model = None
        self._configured_model = None
        self._bindings = None
        self._input_name = None
        self._output_name = None
        self._output_buf = None  # Pre-allocated output buffer
        self._flat_output_size = 0
        self._stride = 0
        self._max_per_class = 0

    def open(self):
        try:
            from hailo_platform import VDevice
        except ImportError as exc:
            raise RuntimeError("hailo_platform package required for Hailo detector") from exc

        hef_path = str(self.config.hef_path)
        if not Path(hef_path).exists():
            raise FileNotFoundError(f"HEF model not found: {hef_path}")

        self._vdevice = VDevice()
        self._infer_model = self._vdevice.create_infer_model(hef_path)

        self._input_name = self._infer_model.input_names[0]
        self._output_name = self._infer_model.output_names[0]

        # Set NMS thresholds on the model output (affects configure())
        out = self._infer_model.output(self._output_name)
        out.set_nms_score_threshold(self.config.confidence_threshold)
        out.set_nms_iou_threshold(self.config.nms_iou_threshold)
        out.set_nms_max_proposals_per_class(self.config.max_boxes)

        # Configure model - creates scheduler + activates streams
        self._configured_model = self._infer_model.configure()

        # Create bindings ONCE and reuse (matches C++ pattern)
        self._bindings = self._configured_model.create_bindings()

        # Query NMS buffer layout
        flat_size = self._infer_model.output(self._output_name).shape[0]
        self._flat_output_size = flat_size
        self._stride = flat_size // self._num_classes
        self._max_per_class = (self._stride - 1) // 5

        # Pre-allocate output buffer (reused each frame)
        self._output_buf = np.zeros(self._flat_output_size, dtype=np.float32)

    def close(self):
        if self._configured_model is not None:
            try:
                self._configured_model.shutdown()
            except Exception:
                pass
            self._configured_model = None
            self._bindings = None
        if self._vdevice is not None:
            try:
                self._vdevice.release()
            except Exception:
                pass
            self._vdevice = None
        self._infer_model = None
        self._output_buf = None

    def detect(self, frame):
        input_tensor = self._preprocess(frame)
        raw_output = self._run_inference(input_tensor)
        return self._postprocess_flat(raw_output)

    def _run_inference(self, input_tensor):
        import numpy as np

        if self._configured_model is None:
            raise RuntimeError("Detector not opened")

        # Set input buffer on existing bindings (reused)
        input_flat = np.ascontiguousarray(input_tensor)
        self._bindings.input().set_buffer(input_flat)

        # Set output buffer (pre-allocated, reused)
        out_buf = np.ascontiguousarray(self._output_buf)
        try:
            self._bindings.output(self._output_name).set_buffer(out_buf)
        except Exception:
            pass  # Some HailoRT versions don't allow manual NMS output buffer

        # Wait for scheduler readiness (matches C++ pattern)
        self._configured_model.wait_for_async_ready(1000)

        # Run inference
        self._configured_model.run([self._bindings], timeout=10000)

        # Read output
        result = self._bindings.output(self._output_name).get_buffer()
        return result

    def _preprocess(self, frame):
        import cv2
        h, w = frame.shape[:2]
        scale = min(self.config.input_width / w, self.config.input_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h))
        dw = self.config.input_width - new_w
        dh = self.config.input_height - new_h
        top, bottom = dh // 2, dh - dh // 2
        left, right = dw // 2, dw - dw // 2
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return padded.astype(np.uint8)

    def _postprocess_flat(self, data):
        import numpy as np
        if data is None:
            return []
        if isinstance(data, (list, tuple)):
            return self._postprocess(data)
        if not isinstance(data, np.ndarray):
            return []
        total = data.shape[0]
        if total == 0:
            return []
        n_classes = self._num_classes
        if total == self._flat_output_size:
            stride = self._stride
            max_per = self._max_per_class
        else:
            stride = total // n_classes
            max_per = (stride - 1) // 5
        detections = []
        ct = self.config.confidence_threshold
        for ci in range(n_classes):
            start = ci * stride
            count = int(data[start])
            if count <= 0:
                continue
            label = self._labels[ci] if ci < len(self._labels) else "class_" + str(ci)
            for di in range(min(count, max_per)):
                pos = start + 1 + di * 5
                if pos + 4 >= total:
                    break
                conf = float(data[pos])
                if conf < ct:
                    continue
                x1 = float(data[pos + 1])
                y1 = float(data[pos + 2])
                x2 = float(data[pos + 3])
                y2 = float(data[pos + 4])
                if x1 < 0 or y1 < 0 or x2 < 0 or y2 < 0 or x2 <= x1 or y2 <= y1:
                    continue
                detections.append(Detection(label=label, confidence=conf, bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1))))
        return detections

    def _postprocess(self, raw):
        if not isinstance(raw, (list, tuple)):
            return []
        dets, ct = [], self.config.confidence_threshold
        for ci, arr in enumerate(raw):
            if not hasattr(arr, "shape") or arr.ndim != 2 or arr.shape[1] != 5:
                continue
            if arr.shape[0] == 0 or ci >= self._num_classes:
                continue
            label = self._labels[ci]
            for row in arr:
                conf = float(row[0])
                if conf < ct:
                    continue
                x1, y1, x2, y2 = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                if any(v < 0 for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                    continue
                dets.append(Detection(label=label, confidence=conf, bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1))))
        return dets

    @staticmethod
    def _load_labels(path):
        import json
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError("Labels file not found: " + str(p))
        data = json.loads(p.read_text(encoding="utf-8"))
        labels = data.get("labels", data.get("names", []))
        if not labels:
            raise ValueError("Labels file " + str(p) + " must contain a labels or names list")
        return labels


def create_detector(config):
    name = config.detector
    if name == "none":
        return NullDetector()
    if name == "hog":
        return HOGPersonDetector()
    if name == "yolo":
        return YoloDetector(config.yolo)
    if name == "hailo":
        detector = HailoYoloDetector(config.hailo)
        detector.open()
        return detector
    raise ValueError("Unsupported detector " + name + ". Use hog, yolo, hailo, or none.")
'''

pathlib.Path("D:/CyberPet/Detect/RaspberryPi/vision/detector.py").write_text(content, encoding="utf-8")
print("Wrote detector.py")
