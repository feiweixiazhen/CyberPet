"""Camera capture test: Camera -> Pi

Tests the upstream camera path: opens the camera, captures one frame,
saves a snapshot image, and prints frame info.

Usage (run from project root):
    # CSI camera (Pi)
    python -m RaspberryPi.scripts.test_camera_capture --backend picamera2

    # USB camera
    python -m RaspberryPi.scripts.test_camera_capture --backend opencv --index 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from RaspberryPi.vision.camera import create_camera
from RaspberryPi.vision.config import CameraConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Test camera capture")
    p.add_argument("--backend", default="opencv", choices=["opencv", "picamera2"])
    p.add_argument("--index", type=int, default=0, help="Camera index (OpenCV only)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--output", default=None, help="Output path for snapshot (default: auto)")
    return p


def main() -> None:
    args = build_parser().parse_args()
    config = CameraConfig(
        backend=args.backend,
        index=args.index,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )

    camera = create_camera(config)
    print(f"Opening camera: backend={args.backend} index={args.index} ...")
    camera.open()
    print(">>> Camera opened successfully")

    import time
    print("Capturing one frame ...")
    for attempt in range(6):
        try:
            frame = camera.read()
            break
        except RuntimeError as exc:
            if attempt < 5:
                time.sleep(0.2)
                continue
            raise RuntimeError(
                "Camera read failed.\n"
                "  - If using CSI camera: try --backend picamera2\n"
                "  - If using USB camera: try --camera-index 0, 1, 2...\n"
                "  - Check camera cable connection"
            ) from exc
    print(f">>> Captured {frame.width}x{frame.height} frame")

    # Save snapshot
    import cv2
    output_path = args.output or f"snapshot_{args.backend}.jpg"
    cv2.imwrite(str(output_path), frame.image)
    print(f">>> Snapshot saved to {output_path}")

    camera.release()
    print("=== Camera test passed ===")


if __name__ == "__main__":
    main()
