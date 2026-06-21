from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CameraConfig:
    backend: str = "opencv"
    index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 15


@dataclass(frozen=True)
class SerialConfig:
    port: str = "/dev/ttyUSB0"
    baudrate: int = 115200
    timeout_s: float = 0.2
    dry_run: bool = True


@dataclass(frozen=True)
class PlannerConfig:
    speed: int = 120
    min_speed: int = 80
    max_speed: int = 180
    turn_ratio: int = 55
    target_label: str = ""
    center_deadband: float = 0.16
    too_close_area_ratio: float = 0.46
    target_lost_timeout_s: float = 0.7
    command_interval_s: float = 0.15
    smoothing_alpha: float = 0.35
    candidate_frames: int = 3


@dataclass(frozen=True)
class YoloConfig:
    model_path: str = "RaspberryPi/models/cyber_pet_ncnn_model"
    confidence_threshold: float = 0.35
    classes: tuple[str, ...] = ("person", "hand", "umbrella", "bag", "obstacle")

@dataclass(frozen=True)
class HailoConfig:
    hef_path: str = "/usr/share/hailo-models/yolov8s_h8l.hef"
    labels_path: str = "RaspberryPi/models/coco_classes.json"
    confidence_threshold: float = 0.35
    nms_iou_threshold: float = 0.45
    input_width: int = 640
    input_height: int = 640
    max_boxes: int = 100
    # rpicam-apps UDP subprocess mode
    rpicam_bin: str = "rpicam-hello"
    post_process_json: str = "RaspberryPi/models/hailo_udp_output.json"
    udp_port: int = 12347
    show_preview: bool = True

@dataclass(frozen=True)
class VisionConfig:
    camera: CameraConfig = CameraConfig()
    serial: SerialConfig = SerialConfig()
    planner: PlannerConfig = PlannerConfig()
    yolo: YoloConfig = YoloConfig()
    hailo: HailoConfig = HailoConfig()
    detector: str = "hailo"
    show_debug: bool = False
    no_display: bool = False


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    return value if isinstance(value, dict) else {}


def load_config(path: str | None) -> VisionConfig:
    if not path:
        return VisionConfig()

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return VisionConfig(
        camera=CameraConfig(**_section(raw, "camera")),
        serial=SerialConfig(**_section(raw, "serial")),
        planner=PlannerConfig(**_section(raw, "planner")),
        yolo=YoloConfig(**_section(raw, "yolo")),
        hailo=HailoConfig(**_section(raw, "hailo")),
        detector=raw.get("detector", "hailo"),
        show_debug=bool(raw.get("show_debug", False)),
        no_display=bool(raw.get("no_display", False)),
    )