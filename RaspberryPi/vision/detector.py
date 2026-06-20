from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from .config import VisionConfig, YoloConfig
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
        boxes, weights = self._hog.detectMultiScale(
            frame,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05,
        )
        detections: list[Detection] = []
        for (x, y, width, height), weight in zip(boxes, weights):
            detections.append(
                Detection(
                    label="person",
                    confidence=float(weight),
                    bbox=(int(x), int(y), int(width), int(height)),
                )
            )
        return detections


class NullDetector(Detector):
    def detect(self, frame: object) -> list[Detection]:
        return []


class YoloDetector(Detector):
    def __init__(self, config: YoloConfig) -> None:
        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLO model path does not exist: {model_path}. "
                "Train/export a model first, or set detector to 'hog'/'none'."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "The 'ultralytics' package is required for detector='yolo'. "
                "Install it with: pip install ultralytics"
            ) from exc

        self._model = YOLO(str(model_path))
        self._confidence_threshold = config.confidence_threshold
        self._allowed_classes = set(config.classes)

    def detect(self, frame: object) -> list[Detection]:
        results = self._model.predict(frame, conf=self._confidence_threshold, verbose=False)
        detections: list[Detection] = []

        for result in results:
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = str(names.get(class_id, class_id))
                if self._allowed_classes and label not in self._allowed_classes:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                detections.append(
                    Detection(
                        label=label,
                        confidence=confidence,
                        bbox=(
                            int(x1),
                            int(y1),
                            int(max(0, x2 - x1)),
                            int(max(0, y2 - y1)),
                        ),
                    )
                )

        return detections


def create_detector(config: VisionConfig) -> Detector:
    name = config.detector
    if name == "none":
        return NullDetector()
    if name == "hog":
        return HOGPersonDetector()
    if name == "yolo":
        return YoloDetector(config.yolo)
    raise ValueError(f"Unsupported detector '{name}'. Use 'hog', 'yolo', or 'none'.")
