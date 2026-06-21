import re
path = r"D:/CyberPet/Detect/RaspberryPi/vision/detector.py"
with open(path, encoding="utf-8") as f:
    src = f.read()
start = src.index("class HailoYoloDetector(Detector):")
end = src.index("def create_detector")
new_class = '''
class HailoYoloDetector(Detector):
    def __init__(self, config):
        self.config = config
        self._labels = self._load_labels(config.labels_path)
        self._num_classes = len(self._labels)
        self._hailo = None
    def open(self):
        try:
            from picamera2.devices.hailo import Hailo
        except ImportError as exc:
            raise RuntimeError("picamera2 with Hailo support required") from exc
        self._hailo = Hailo(str(self.config.hef_path))
    def close(self):
        if self._hailo is not None:
            try:
                self._hailo.close()
            except Exception:
                pass
            self._hailo = None
    def detect(self, frame):
        input_tensor = self._preprocess(frame)
        raw_output = self._hailo.run(input_tensor)
        return self._postprocess(raw_output)
    def _preprocess(self, frame):
        import cv2, numpy as np
        h, w = frame.shape[:2]
        scale = min(self.config.input_width / w, self.config.input_height / h)
        r = cv2.resize(frame, (int(w*scale), int(h*scale)))
        dw, dh = self.config.input_width - int(w*scale), self.config.input_height - int(h*scale)
        p = cv2.copyMakeBorder(r, dh//2, dh-dh//2, dw//2, dw-dw//2, cv2.BORDER_CONSTANT, value=(114,114,114))
        return p.astype(np.uint8)
    def _postprocess(self, raw):
        if not isinstance(raw, (list, tuple)):
            return []
        dets, ct = [], self.config.confidence_threshold
        for ci, arr in enumerate(raw):
            if not hasattr(arr, 'shape') or arr.ndim != 2 or arr.shape[1] != 5:
                continue
            if arr.shape[0] == 0 or ci >= self._num_classes:
                continue
            label = self._labels[ci]
            for row in arr:
                conf = float(row[0])
                if conf < ct: continue
                x1, y1, x2, y2 = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                if x1 < 0 or y1 < 0 or x2 < 0 or y2 < 0 or x2 <= x1 or y2 <= y1: continue
                dets.append(Detection(label=label, confidence=conf, bbox=(int(x1),int(y1),int(x2-x1),int(y2-y1))))
        return dets
    def _load_labels(self, path):
        import json
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Labels file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        labels = data.get("labels", data.get("names", []))
        if not labels:
            raise ValueError(f"Labels file {p} must contain labels list")
        return labels
'''
src = src[:start] + new_class + src[end:]
with open(path, "w", encoding="utf-8") as f:
    f.write(src)
print("OK")
