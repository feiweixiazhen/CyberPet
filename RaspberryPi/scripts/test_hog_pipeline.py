"""Full vision pipeline test (HOG, no YOLO model needed)

Tests camera -> HOG detection -> MotionPlanner -> print/send commands.

Usage (run from project root):

    # CSI camera (Pi)
    python -m RaspberryPi.scripts.test_hog_pipeline --backend picamera2 --no-display

    # USB camera (OpenCV)
    python -m RaspberryPi.scripts.test_hog_pipeline --no-display

    # With debug window (requires display)
    python -m RaspberryPi.scripts.test_hog_pipeline --backend picamera2 --debug

    # Full chain with real MCU
    python -m RaspberryPi.scripts.test_hog_pipeline --backend picamera2 --live-mcu --port /dev/ttyUSB0
"""

from __future__ import annotations

import argparse
import sys
import time

from RaspberryPi.vision.camera import create_camera
from RaspberryPi.vision.config import CameraConfig, SerialConfig, PlannerConfig, VisionConfig
from RaspberryPi.vision.detector import HOGPersonDetector
from RaspberryPi.vision.events import VisionEvent
from RaspberryPi.vision.mcu_client import McuClient
from RaspberryPi.vision.motion_planner import MotionPlanner


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Test HOG vision pipeline")
    p.add_argument("--backend", default="opencv", choices=["opencv", "picamera2"])
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--port", default="/dev/ttyUSB0", help="MCU serial port")
    p.add_argument("--live-mcu", action="store_true", help="Actually send commands to MCU")
    p.add_argument("--debug", action="store_true", help="Show OpenCV debug window")
    p.add_argument("--no-display", action="store_true", help="Run headless")
    p.add_argument("--duration", type=float, default=30.0, help="How long to run (seconds)")
    return p


def main() -> None:
    args = build_parser().parse_args()

    # Configs
    camera_config = CameraConfig(
        backend=args.backend,
        index=args.camera_index,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    serial_config = SerialConfig(
        port=args.port,
        baudrate=115200,
        timeout_s=0.2,
        dry_run=not args.live_mcu,
    )
    planner_config = PlannerConfig()

    # Components
    camera = create_camera(camera_config)
    detector = HOGPersonDetector()
    planner = MotionPlanner(planner_config)
    mcu = McuClient(serial_config)

    cv2 = None
    if args.debug and not args.no_display:
        import cv2 as _cv2
        cv2 = _cv2

    show_header = True
    started = time.monotonic()

    try:
        mcu.open()
        camera.open()
        print(f">>> Camera opened ({args.backend}:{args.camera_index})")
        mode = "LIVE" if args.live_mcu else "DRY-RUN"
        print(f">>> MCU serial mode: {mode}")
        mode_note = " (press Q on window to quit)" if cv2 else " (Ctrl+C to stop)"
        print(f">>> Running for {args.duration}s{mode_note}")
        print()

        while True:
            elapsed = time.monotonic() - started
            if elapsed > args.duration:
                print(f"\n>>> Duration ({args.duration}s) reached")
                break

            # Camera (with retry on first few failures)
            try:
                frame = camera.read()
            except RuntimeError as exc:
                retries = getattr(camera, "_read_retries", 5)
                if retries > 0:
                    camera._read_retries = retries - 1
                    time.sleep(0.2)
                    continue
                raise RuntimeError(
                    "Camera read failed repeatedly.\n"
                    "  - If using CSI camera: try --backend picamera2\n"
                    "  - If using USB camera: try --camera-index 0, 1, 2...\n"
                    "  - Check camera cable connection\n"
                    "  - Run: python -m RaspberryPi.scripts.test_camera_capture --backend picamera2"
                ) from exc

            # Detect (HOG)
            detections = detector.detect(frame.image)

            # Plan
            event = VisionEvent.from_detections(frame.width, frame.height, detections)
            result = planner.plan(event)

            # Log
            labels = ", ".join(sorted(set(d.label for d in detections))) if detections else "none"
            action = f"{result.command.kind}"
            if result.command.kind != "STOP":
                action += f" {result.command.speed}"
                if result.command.ratio:
                    action += f" {result.command.ratio}"
            if show_header:
                print(f"  {'frame':>6}  {'dets':>4}  {'labels':22}  {'state':12}  {'action':20}  {'reason'}")
                print(f"  {'-'*6}  {'-'*4}  {'-'*22}  {'-'*12}  {'-'*20}  ............")
                show_header = False
            print(f"  {int(elapsed):>6}  {len(detections):>4}  {labels:22}  {result.state.value:12}  {action:20}  {result.command.reason}")

            # Send to MCU if planner decides
            if result.should_send:
                if args.live_mcu:
                    mcu_resp = mcu.send_motion(result.command)
                    print(f"    >>> [MCU] TX: {result.command.to_mcu_text():20}  RX: {mcu_resp.response!r}")
                else:
                    print(f"    >>> [DRY-RUN] {result.command.to_mcu_text()}")

            # Debug display
            if cv2 is not None:
                from RaspberryPi.vision.service import _draw_debug
                _draw_debug(cv2, frame.image, detections, result.state.value, result.command.reason)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\n>>> User pressed Q to quit")
                    break

            # Throttle
            sleep_s = max(0.0, (1.0 / args.fps) - (time.monotonic() - started + elapsed))
            if sleep_s:
                time.sleep(sleep_s)

    except KeyboardInterrupt:
        print("\n>>> Interrupted by user")
    finally:
        try:
            mcu.send_text("STOP")
            print(">>> STOP sent to MCU")
        finally:
            camera.release()
            mcu.close()
            if cv2 is not None:
                cv2.destroyAllWindows()
            print("=== HOG pipeline test finished ===")


if __name__ == "__main__":
    main()
