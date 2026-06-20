from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]

    @property
    def area(self) -> int:
        _, _, width, height = self.bbox
        return max(0, width) * max(0, height)

    @property
    def center_x(self) -> float:
        x, _, width, _ = self.bbox
        return x + width / 2


@dataclass(frozen=True)
class VisionEvent:
    timestamp: float
    source: str
    frame_width: int
    frame_height: int
    detections: list[Detection]

    @classmethod
    def from_detections(
        cls, frame_width: int, frame_height: int, detections: list[Detection]
    ) -> "VisionEvent":
        return cls(
            timestamp=time.time(),
            source="vision_service",
            frame_width=frame_width,
            frame_height=frame_height,
            detections=detections,
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["topic"] = "vision/detections"
        return data


MotionKind = Literal["STOP", "FORWARD", "TURN_LEFT", "TURN_RIGHT"]


@dataclass(frozen=True)
class MotionCommand:
    kind: MotionKind
    speed: int = 0
    ratio: int = 0
    reason: str = ""

    def to_mcu_text(self) -> str:
        if self.kind == "STOP":
            return "STOP"
        if self.kind == "FORWARD":
            return f"FORWARD {self.speed}"
        if self.kind == "TURN_LEFT":
            return f"TURN_LEFT {self.speed} {self.ratio}"
        if self.kind == "TURN_RIGHT":
            return f"TURN_RIGHT {self.speed} {self.ratio}"
        raise ValueError(f"Unsupported command: {self.kind}")
