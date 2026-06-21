from __future__ import annotations

import argparse
import logging
import time

from .camera import create_camera
from .config import load_config
from .detector import create_detector
from .events import VisionEvent
from .mcu_client import McuClient
from .motion_planner import MotionPlanner
from .publisher import JsonLinePublisher

LOG = logging.getLogger(__name__)


def _has_camera(detector) -> bool:
    return not getattr(detector, "camera_managed", False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cyber Pet Raspberry Pi vision service")
    parser.add_argument("--config", help="Path to JSON config file")
    parser.add_argument("--backend", choices=["opencv", "picamera2"], help="Override camera backend")
    parser.add_argument("--camera-index", type=int, help="Override camera index")
    parser.add_argument("--serial-port", help="Override MCU serial port")
    parser.add_argument("--live-mcu", action="store_true", help="Send commands to the real MCU serial port")
    parser.add_argument("--debug", action="store_true", help="Show detection boxes")
    parser.add_argument("--no-display", action="store_true", help="Run without an OpenCV display window")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)

    camera_config = config.camera
    serial_config = config.serial
    if args.camera_index is not None:
        camera_config = type(camera_config)(**{**camera_config.__dict__, "index": args.camera_index})
    if args.backend:
        camera_config = type(camera_config)(**{**camera_config.__dict__, "backend": args.backend})
    if args.serial_port:
        serial_config = type(serial_config)(**{**serial_config.__dict__, "port": args.serial_port})
    if args.live_mcu:
        serial_config = type(serial_config)(**{**serial_config.__dict__, "dry_run": False})

    show_debug = args.debug or config.show_debug
    no_display = args.no_display or config.no_display

    camera = create_camera(camera_config)
    detector = create_detector(type(config)(
        camera=camera_config,
        serial=serial_config,
        planner=config.planner,
        yolo=config.yolo,
        detector=config.detector,
        show_debug=show_debug,
        no_display=no_display,
    ))
    planner = MotionPlanner(config.planner)
    publisher = JsonLinePublisher()
    mcu = McuClient(serial_config)

    needs_camera = _has_camera(detector)
    if needs_camera:
        LOG.info("Detector uses Python camera (%s)", config.detector)
    else:
        LOG.info("Detector manages its own camera (rpicam-hello subprocess)")

    cv2 = None
    if show_debug and not no_display:
        import cv2 as _cv2
        cv2 = _cv2

    try:
        mcu.open()
        mcu.handshake()
        if needs_camera:
            camera.open()
        while True:
            started = time.monotonic()
            if needs_camera:
                frame = camera.read()
                detections = detector.detect(frame.image)
                frame_w, frame_h = frame.width, frame.height
            else:
                detections = detector.detect()
                frame_w, frame_h = 1640, 1232
            event = VisionEvent.from_detections(frame_w, frame_h, detections)
            publisher.publish(event)

            result = planner.plan(event)
            if result.should_send:
                mcu.send_motion(result.command)

            if cv2 is not None:
                if needs_camera:
                    _draw_debug(cv2, frame.image, detections, result.state.value, result.command.reason)
                else:
                    _draw_debug_rpicam(cv2, detections, frame_w, frame_h, result.state.value, result.command.reason)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            elapsed = time.monotonic() - started
            sleep_s = max(0.0, (1.0 / max(1, camera_config.fps)) - elapsed)
            if sleep_s:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            mcu.send_text("STOP")
        finally:
            if needs_camera:
                camera.release()
            mcu.close()
            if cv2 is not None:
                cv2.destroyAllWindows()


def _draw_debug(cv2, image, detections, state, reason):
    for detection in detections:
        x, y, width, height = detection.bbox
        cv2.rectangle(image, (x, y), (x + width, y + height), (0, 220, 0), 2)
        label = "%s %.2f" % (detection.label, detection.confidence)
        cv2.putText(image, label, (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
    cv2.putText(image, "%s: %s" % (state, reason), (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
    cv2.imshow("Cyber Pet Vision", image)


def _draw_debug_rpicam(cv2, detections, frame_w, frame_h, state, reason):
    import numpy as np
    # Scale to fit within 640x480 display
    MAX_W, MAX_H = 640, 480
    scale = min(MAX_W / frame_w, MAX_H / frame_h)
    disp_w, disp_h = int(frame_w * scale), int(frame_h * scale)
    canvas = np.zeros((disp_h, disp_w, 3), dtype=np.uint8)
    for det in detections:
        x, y, w, h = det.bbox
        x1, y1 = x * scale, y * scale
        x2, y2 = (x + w) * scale, (y + h) * scale
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
        label = "%s %.2f" % (det.label, det.confidence)
        cv2.putText(canvas, label, (int(x1), int(max(15, y1 - 6))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
    cv2.putText(canvas, "%s: %s" % (state, reason), (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
    cv2.imshow("Cyber Pet Vision (rpicam)", canvas)
