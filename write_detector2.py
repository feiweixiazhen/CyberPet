import pathlib

content = '''from __future__ import annotations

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
    """Hailo-accelerated YOLO detector using ConfiguredNetwork + InferVStreams."""

    def __init__(self, config):
        self.config = config
        self._labels = self._load_labels(config.labels_path)
        self._num_classes = len(self._labels)
        self._vdevice = None
        self._network_group = None  # ConfiguredNetwork
        self._input_vstream_info = None
        self._output_vstream_info = None
        self._flat_output_size = 0
        self._stride = 0
        self._max_per_class = 0

    def open(self):
        try:
            from hailo_platform import VDevice, HEF, FormatType, FormatFlags
        except ImportError as exc:
            raise RuntimeError("hailo_platform package required for Hailo detector") from exc

        hef_path = str(self.config.hef_path)
        if not Path(hef_path).exists():
            raise FileNotFoundError(f"HEF model not found: {hef_path}")

        self._vdevice = VDevice()
        hef = HEF(hef_path)

        configured_networks = self._vdevice.configure(hef)
        if not configured_networks:
            raise RuntimeError("No network groups configured from HEF")
        self._network_group = configured_networks[0]

        # Get stream info
        input_infos = self._network_group.get_input_vstream_infos()
        output_infos = self._network_group.get_output_vstream_infos()
        if not input_infos:
            raise RuntimeError("No input vstreams")
        if not output_infos:
            raise RuntimeError("No output vstreams")
        self._input_vstream_info = input_infos[0]
        self._output_vstream_info = output_infos[0]

        # NMS output shape
        out_shape = self._output_vstream_info.shape  # (10, 5, 100) or (classes, 5, max_per)
        if len(out_shape) == 3:
            nms_classes = out_shape[0]
            nms_max_per = out_shape[2]
        else:
            # Fallback: flat buffer
            nms_classes = self._num_classes
            nms_max_per = self.config.max_boxes

        self._flat_output_size = nms_classes * (1 + nms_max_per * 5)
        self._stride = self._flat_output_size // nms_classes
        self._max_per_class = nms_max_per

    def close(self):
        if self._network_group is not None:
            try:
                self._network_group.deactivate()
            except Exception:
                pass
            self._network_group = None
        if self._vdevice is not None:
            try:
                self._vdevice.release()
            except Exception:
                pass
            self._vdevice = None

    def detect(self, frame):
        input_tensor = self._preprocess(frame)
        raw_output = self._run_inference(input_tensor)
        return self._postprocess_flat(raw_output)

    def _run_inference(self, input_tensor):
        try:
            from hailo_platform import InputVStreams, OutputVStreams, FormatType, InferVStreams
        except ImportError:
            from hailo_platform import InputVStreams, OutputVStreams, FormatType

        if self._network_group is None:
            raise RuntimeError("Detector not opened")

        # Configure stream params to accept raw uint8 input and float32 output
        input_vstreams = {self._input_vstream_info.name: input_tensor}
        output_vstreams = [self._output_vstream_info.name]

        # Activate the network group
        self._network_group.activate()

        # Use InferVStreams if available (high-level API)
        try:
            import hailo_platform
            if hasattr(hailo_platform, 'InferVStreams'):
                ivs = hailo_platform.InferVStreams(self._network_group)
                # Set NMS thresholds
                ivs.set_nms_score_threshold(self.config.confidence_threshold)
                ivs.set_nms_iou_threshold(self.config.nms_iou_threshold)
                ivs.set_nms_max_proposals_per_class(self.config.max_boxes)
                results = ivs.infer(input_vstreams)
                return results
        except Exception:
            pass

        # Fallback: manual VStreams
        ivs = InputVStreams(self._network_group, [self._input_vstream_info])
        ovs = OutputVStreams(self._network_group, [self._output_vstream_info])

        # Write input
        ivs.write(input_tensor.tobytes())

        # Read output
        output_bytes = ovs.read(self._output_vstream_info.name)
        result = np.frombuffer(output_bytes, dtype=np.float32)

        # Deactivate
        self._network_group.deactivate()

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
            label = self._labels[ci] if ci < len(self._labels) else f"class_{ci}"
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
            raise FileNotFoundError(f"Labels file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        labels = data.get("labels", data.get("names", []))
        if not labels:
            raise ValueError(f"Labels file {p} must contain a labels or names list")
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
    raise ValueError(f"Unsupported detector {name}. Use hog, yolo, hailo, or none.")
'''

pathlib.Path("D:/CyberPet/Detect/RaspberryPi/vision/detector.py").write_text(content, encoding="utf-8")
print(f"Wrote {len(content)} chars")
