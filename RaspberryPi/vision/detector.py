
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from .config import VisionConfig, YoloConfig, HailoConfig
import numpy as np
from .events import Detection


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: object) -> list[Detection]:
        raise NotImplementedError

    @property
    def camera_managed(self) -> bool:
        """If True, the detector manages its own camera (e.g. rpicam subprocess)."""
        return False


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
            raise FileNotFoundError(f"YOLO model path does not exist: {model_path}.")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics package required for detector=yolo") from exc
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
    """Legacy detector using direct HailoRT API (may not work on Pi)."""

    def __init__(self, config):
        self.config = config
        self._labels = self._load_labels(config.labels_path)
        self._num_classes = len(self._labels)
        self._vdevice = None
        self._network_group = None
        self._flat_output_size = 0
        self._stride = 0
        self._max_per_class = 0
        self._activated = False

    def open(self):
        try:
            from hailo_platform import VDevice, HEF
        except ImportError as exc:
            raise RuntimeError("hailo_platform package required") from exc
        hef_path = str(self.config.hef_path)
        if not Path(hef_path).exists():
            raise FileNotFoundError(f"HEF not found: {hef_path}")
        self._vdevice = VDevice()
        hef = HEF(hef_path)
        nets = self._vdevice.configure(hef)
        if not nets:
            raise RuntimeError("No network groups")
        self._network_group = nets[0]
        out_infos = self._network_group.get_output_vstream_infos()
        if not out_infos:
            raise RuntimeError("No output vstreams")
        out_shape = out_infos[0].shape
        if len(out_shape) == 3:
            nms_classes, nms_max_per = out_shape[0], out_shape[2]
        else:
            nms_classes, nms_max_per = self._num_classes, self.config.max_boxes
        self._flat_output_size = nms_classes * (1 + nms_max_per * 5)
        self._stride = self._flat_output_size // self._num_classes
        self._max_per_class = nms_max_per

    def close(self):
        if self._vdevice is not None:
            try:
                self._vdevice.release()
            except Exception:
                pass
            self._vdevice = None
        self._network_group = None

    def _ensure_activated(self):
        if not self._activated and self._network_group is not None:
            self._network_group.activate()
            self._activated = True

    def detect(self, frame):
        input_tensor = self._preprocess(frame)
        raw_output = self._run_inference(input_tensor)
        return self._postprocess_flat(raw_output)

    def _run_inference(self, input_tensor):
        if self._network_group is None:
            raise RuntimeError("Detector not opened")
        self._ensure_activated()
        try:
            input_data = np.ascontiguousarray(input_tensor).tobytes()
            fresh_in = self._network_group.get_input_vstream_infos()
            fresh_out = self._network_group.get_output_vstream_infos()

            from hailo_platform.pyhailort.pyhailort import InputVStreams
            ivs = InputVStreams(self._network_group, fresh_in)
            try:
                in_vs = ivs.get(fresh_in[0].name)
            except KeyError:
                for k in dir(ivs):
                    pass
                raise

            in_vs.write(input_data)

            from hailo_platform.pyhailort.pyhailort import OutputVStreams
            ovs = OutputVStreams(self._network_group, fresh_out)
            out_vs = ovs.get(fresh_out[0].name)
            result_bytes = out_vs.read()
            result = np.frombuffer(result_bytes, dtype=np.float32)
            return result
        except Exception as e:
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
        if not isinstance(data, np.ndarray) or data.ndim not in (1,):
            return []
        total = data.shape[0]
        if total == 0:
            return []
        n_classes = self._num_classes
        if self._flat_output_size > 0 and total == self._flat_output_size:
            stride = self._stride
            max_per = self._max_per_class
        elif total > 0 and n_classes > 0 and total % n_classes == 0:
            stride = total // n_classes
            max_per = (stride - 1) // 5
        else:
            return []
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
            raise FileNotFoundError("Labels not found: " + str(p))
        data = json.loads(p.read_text(encoding="utf-8"))
        labels = data.get("labels", data.get("names", []))
        if not labels:
            raise ValueError("Labels file " + str(p) + " must contain labels/names")
        return labels


class HailoRpicamDetector(Detector):
    """Use rpicam-hello subprocess + UDP for Hailo NPU inference."""

    START_DELIMITER = 0xDDCCBBAA
    PACKET_SIZE = 280  # bytes per UDP detection packet

    def __init__(self, config):
        self.config = config
        self._labels = self._load_labels(config.labels_path)
        self._process = None
        self._socket = None
        self._running = False
        self._thread = None
        import threading
        self._lock = threading.Lock()
        self._latest = []  # [(timestamp, Detection), ...]

    @property
    def camera_managed(self) -> bool:
        return True

    def open(self):
        """Start UDP listener + rpicam-hello subprocess."""
        import socket
        import subprocess
        import threading

        json_path = Path(self.config.post_process_json)
        if not json_path.exists():
            raise FileNotFoundError("Post-process JSON not found: " + str(json_path))

        # Start UDP listener
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind(("127.0.0.1", self.config.udp_port))
        self._socket.settimeout(0.5)

        self._running = True
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

        # Start rpicam-hello subprocess
        import time
        show_preview = getattr(self.config, 'show_preview', True)
        cmd = [self.config.rpicam_bin]
        if show_preview:
            cmd.append("--qt-preview")
        else:
            cmd.append("--nopreview")
        cmd += ["-t", "0",
                "--post-process-file", str(json_path.resolve()),
                "--lores-width", str(self.config.input_width),
                "--lores-height", str(self.config.input_height)]

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        time.sleep(1.0)  # Wait for startup
        if self._process.poll() is not None:
            stderr = self._process.stderr.read().decode("utf-8", errors="replace")
            self._running = False
            self._process = None
            msg = "rpicam-hello failed to start.\n" + stderr
            raise RuntimeError(msg)

    def detect(self, frame=None):
        """Return detections received within the last 0.5 seconds."""
        import time
        now = time.monotonic()
        cutoff = now - 0.5
        with self._lock:
            return [d for t, d in self._latest if t >= cutoff]

    def detect_from_bytes(self, data: bytes):
        """Parse raw UDP bytes into a list of Detections (for testing)."""
        import struct
        from .events import Detection
        detections = []
        offset = 0
        while offset + self.PACKET_SIZE <= len(data):
            delim = struct.unpack_from("<I", data, offset)[0]
            if delim != self.START_DELIMITER:
                offset += 1
                continue
            x = struct.unpack_from("<i", data, offset + 4)[0]
            y = struct.unpack_from("<i", data, offset + 8)[0]
            w = struct.unpack_from("<i", data, offset + 12)[0]
            h = struct.unpack_from("<i", data, offset + 16)[0]
            name_bytes = data[offset + 21:offset + 276]
            name = name_bytes.split(b"\x00")[0].decode("utf-8", errors="replace")
            confidence = struct.unpack_from("<f", data, offset + 276)[0]
            detections.append(Detection(label=name, confidence=confidence, bbox=(x, y, w, h)))
            offset += self.PACKET_SIZE
        return detections

    def _listen_loop(self):
        """UDP listener thread: receive and parse binary detection packets."""
        import struct
        import socket
        import time
        from .events import Detection

        while self._running:
            try:
                data, addr = self._socket.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break

            # Parse 280-byte packet(s)
            offset = 0
            while offset + self.PACKET_SIZE <= len(data):
                delim = struct.unpack_from("<I", data, offset)[0]
                if delim != self.START_DELIMITER:
                    offset += 1
                    continue

                x = struct.unpack_from("<i", data, offset + 4)[0]
                y = struct.unpack_from("<i", data, offset + 8)[0]
                w = struct.unpack_from("<i", data, offset + 12)[0]
                h = struct.unpack_from("<i", data, offset + 16)[0]

                # Name: 255 bytes starting at offset 21, null-terminated
                name_bytes = data[offset + 21:offset + 276]
                name = name_bytes.split(b"\x00")[0].decode("utf-8", errors="replace")

                confidence = struct.unpack_from("<f", data, offset + 276)[0]

                det = Detection(label=name, confidence=confidence, bbox=(x, y, w, h))

                now = time.monotonic()
                with self._lock:
                    self._latest.append((now, det))
                    # Prune entries older than 1 second
                    cutoff = now - 1.0
                    self._latest = [(ts, d) for ts, d in self._latest if ts >= cutoff]

                offset += self.PACKET_SIZE

    def close(self):
        self._running = False
        import subprocess
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None
        if self._socket is not None:
            try:
                self._socket.close()
            except OSError:
                pass
            self._socket = None

    @staticmethod
    def _load_labels(path):
        import json
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError("Labels not found: " + str(p))
        data = json.loads(p.read_text(encoding="utf-8"))
        labels = data.get("labels", data.get("names", []))
        if not labels:
            raise ValueError("Labels file " + str(p) + " must contain labels/names")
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
        detector = HailoRpicamDetector(config.hailo)
        detector.open()
        return detector
    raise ValueError("Unsupported detector: " + name)