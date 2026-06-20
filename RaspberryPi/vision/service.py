from __future__ import annotations

import argparse
import time

from .camera import create_camera
from .config import load_config
from .detector import create_detector
from .events import VisionEvent
from .mcu_client import McuClient
from .motion_planner import MotionPlanner
from .publisher import JsonLinePublisher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cyber Pet Raspberry Pi vision service")
    parser.add_argument("--config", help="Path to JSON config file")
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

    cv2 = None
    if show_debug and not no_display:
        import cv2 as _cv2

        cv2 = _cv2

    try:
        mcu.open()
        mcu.handshake()
        camera.open()
        while True:
            started = time.monotonic()
            frame = camera.read()
            detections = detector.detect(frame.image)
            event = VisionEvent.from_detections(frame.width, frame.height, detections)
            publisher.publish(event)

            result = planner.plan(event)
            if result.should_send:
                mcu.send_motion(result.command)

            if cv2 is not None:
                _draw_debug(cv2, frame.image, detections, result.state.value, result.command.reason)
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
            camera.release()
            mcu.close()
            if cv2 is not None:
                cv2.destroyAllWindows()


def _draw_debug(cv2, image: object, detections: list, state: str, reason: str) -> None:
    for detection in detections:
        x, y, width, height = detection.bbox
        cv2.rectangle(image, (x, y), (x + width, y + height), (0, 220, 0), 2)
        cv2.putText(
            image,
            f"{detection.label} {detection.confidence:.2f}",
            (x, max(15, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 0),
            1,
        )
    cv2.putText(image, f"{state}: {reason}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
    cv2.imshow("Cyber Pet Vision", image)
