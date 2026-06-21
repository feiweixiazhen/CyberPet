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
    """Hailo-accelerated YOLO detector using ConfiguredNetwork + VStreams API.
    
    Flows:
      1. Try picamera2.devices.hailo.Hailo (proven to avoid STREAM_NOT_ACTIVATED)
      2. Fallback: direct ConfiguredNetwork + InputVStream/OutputVStream
      3. Manual flat NMS buffer parsing
    """

    def __init__(self, config):
        self.config = config
        self._labels = self._load_labels(config.labels_path)
        self._num_classes = len(self._labels)
        self._pipeline = None  # One of: "hailo_class", "vstreams"
        self._hailo = None      # picamera2.devices.hailo.Hailo instance
        self._vdevice = None
        self._network_group = None
        self._input_info = None
        self._output_info = None
        self._flat_output_size = 0
        self._stride = 0
        self._max_per_class = 0

    def open(self):
        # Try the Hailo class first (proven to avoid STREAM_NOT_ACTIVATED)
        if self._try_open_hailo_class():
            return
        
        # Fallback: ConfiguredNetwork
        self._try_open_vstreams()

    def _try_open_hailo_class(self):
        try:
            from picamera2.devices.hailo import Hailo
        except ImportError:
            return False

        hef_path = str(self.config.hef_path)
        if not Path(hef_path).exists():
            raise FileNotFoundError(f"HEF model not found: {hef_path}")

        try:
            self._hailo = Hailo(hef_path)
            self._pipeline = "hailo_class"
            
            # Query model info
            self._input_shape = self._hailo.get_input_shape()
            out_names = self._hailo.infer_model.output_names
            out = self._hailo.infer_model.output(out_names[0])
            
            # Try to set NMS thresholds
            try:
                out.set_nms_score_threshold(self.config.confidence_threshold)
                out.set_nms_iou_threshold(self.config.nms_iou_threshold)
                out.set_nms_max_proposals_per_class(self.config.max_boxes)
            except Exception:
                pass
            
            # Query flat output size
            flat_size = out.shape[0]
            self._flat_output_size = flat_size
            self._stride = flat_size // self._num_classes
            self._max_per_class = (self._stride - 1) // 5
            
            return True
        except Exception as e:
            print(f"[Hailo] Hailo class init failed: {e}, trying direct API...")
            try:
                self._hailo.close()
            except Exception:
                pass
            self._hailo = None
            return False

    def _try_open_vstreams(self):
        try:
            from hailo_platform import VDevice, HEF, FormatType
        except ImportError as exc:
            raise RuntimeError("hailo_platform package required for Hailo detector") from exc

        hef_path = str(self.config.hef_path)
        if not Path(hef_path).exists():
            raise FileNotFoundError(f"HEF model not found: {hef_path}")

        self._vdevice = VDevice()
        hef = HEF(hef_path)
        networks = self._vdevice.configure(hef)
        if not networks:
            raise RuntimeError("No network groups configured from HEF")
        self._network_group = networks[0]

        input_infos = self._network_group.get_input_vstream_infos()
        output_infos = self._network_group.get_output_vstream_infos()
        if not input_infos:
            raise RuntimeError("No input vstreams")
        if not output_infos:
            raise RuntimeError("No output vstreams")
        self._input_info = input_infos[0]
        self._output_info = output_infos[0]

        # NMS output shape
        out_shape = self._output_info.shape
        if len(out_shape) == 3:
            nms_classes = out_shape[0]
            nms_max_per = out_shape[2]
        else:
            nms_classes = self._num_classes
            nms_max_per = self.config.max_boxes

        self._flat_output_size = nms_classes * (1 + nms_max_per * 5)
        self._stride = self._flat_output_size // nms_classes
        self._max_per_class = nms_max_per
        self._pipeline = "vstreams"

    def close(self):
        if self._pipeline == "hailo_class" and self._hailo is not None:
            try:
                self._hailo.close()
            except Exception:
                pass
            self._hailo = None
        elif self._pipeline == "vstreams":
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
        self._pipeline = None

    def detect(self, frame):
        input_tensor = self._preprocess(frame)
        
        if self._pipeline == "hailo_class":
            return self._detect_hailo_class(input_tensor)
        elif self._pipeline == "vstreams":
            return self._detect_vstreams(input_tensor)
        
        raise RuntimeError("Detector not opened")

    def _detect_hailo_class(self, input_tensor):
        raw = self._hailo.run(input_tensor)
        # raw is list of arrays [(n, 5), ...] or flat buffer
        return self._postprocess_flat(raw)

    def _detect_vstreams(self, input_tensor):
        import time
        
        try:
            # Activate network group
            self._network_group.activate()
            
            # Create input vstream and write
            from hailo_platform.pyhailort import InputVStream, OutputVStream
            import numpy as np
            
            input_data = np.ascontiguousarray(input_tensor).tobytes()
            
            ivs = InputVStream(self._network_group, self._input_info)
            ivs.write(input_data)
            
            # Read output
            ovs = OutputVStream(self._network_group, self._output_info)
            output_bytes = ovs.read()
            result = np.frombuffer(output_bytes, dtype=np.float32)
            
            # Deactivate
            self._network_group.deactivate()
            
            return result
        except Exception as e:
            # Fallback: try Hailo class if available
            if self._hailo is not None:
                try:
                    return self._hailo.run(input_tensor)
                except Exception:
                    pass
            raise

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
        if self._flat_output_size > 0 and total == self._flat_output_size:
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
