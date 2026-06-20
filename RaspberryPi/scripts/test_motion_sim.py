#!/usr/bin/env python3
"""Motion planner simulation test - simulate detections, drive the car.

Sends simulated target positions through the motion planner to verify
the car responds correctly (no camera or YOLO model needed).

Usage:
    # Dry-run (print only)
    python -m RaspberryPi.scripts.test_motion_sim

    # Live control (with CH340 connected)
    python -m RaspberryPi.scripts.test_motion_sim --live --port /dev/ttyUSB0

    # Repeat a single scenario N times
    python -m RaspberryPi.scripts.test_motion_sim --scenario left --repeat 3
"""

from __future__ import annotations

import argparse
import time
import sys

from RaspberryPi.vision.config import PlannerConfig, SerialConfig
from RaspberryPi.vision.events import Detection, MotionCommand, VisionEvent
from RaspberryPi.vision.motion_planner import MotionPlanner
from RaspberryPi.vision.mcu_client import McuClient


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Motion planner simulation")
    p.add_argument("--port", default="/dev/ttyUSB0", help="MCU serial port")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--live", action="store_true", help="Actually send commands to MCU")
    p.add_argument("--scenario", default="all", choices=["all", "none", "center", "left", "right", "close", "chase"])
    p.add_argument("--repeat", type=int, default=1, help="Repeat scenario N times")
    return p


# ── Scenario definitions ──

def make_event(bbox: tuple[int, int, int, int] | None, w: int = 640, h: int = 480) -> VisionEvent:
    dets = [] if bbox is None else [Detection("person", 1.0, bbox)]
    return VisionEvent.from_detections(w, h, dets)


SCENARIOS = {
    "none": [
        ("No target - should STOP", None),
    ],
    "center": [
        ("Person centered - should go FORWARD", (270, 120, 100, 220)),
    ],
    "left": [
        ("Person on left - should TURN_LEFT", (20, 120, 120, 220)),
    ],
    "right": [
        ("Person on right - should TURN_RIGHT", (500, 120, 100, 220)),
    ],
    "close": [
        ("Person too close - should STOP", (80, 40, 520, 440)),
    ],
    "chase": [
        ("[1/6] No target - IDLE", None),
        ("[2/6] Person appears left - CANDIDATE", (20, 120, 120, 220)),
        ("[3/6] Person still left - TRACKING, TURN_LEFT", (20, 120, 120, 220)),
        ("[4/6] Person moves center - TRACKING, FORWARD", (270, 120, 100, 220)),
        ("[5/6] Person moves right - TRACKING, TURN_RIGHT", (500, 120, 100, 220)),
        ("[6/6] Person disappears - LOST, STOP", None),
    ],
}


def run_scenario(
    planner: MotionPlanner,
    mcu: McuClient | None,
    steps: list[tuple[str, tuple | None]],
    delay: float = 1.0,
    live: bool = False,
) -> None:
    for desc, bbox in steps:
        event = make_event(bbox)
        result = planner.plan(event)

        action = result.command.to_mcu_text()
        print(f"  {desc}")
        print(f"    state={result.state.value:12}  command={action:20}  reason={result.command.reason}")

        if result.should_send:
            if live and mcu:
                resp = mcu.send_motion(result.command)
                print(f"    >>> [MCU] TX: {action}  RX: {resp.response!r}")
            else:
                print(f"    >>> [DRY-RUN] {action}")

        print()
        time.sleep(delay)


def main() -> None:
    args = build_parser().parse_args()
    planner = MotionPlanner(PlannerConfig(candidate_frames=1))

    mcu = None
    if args.live:
        config = SerialConfig(port=args.port, baudrate=args.baud, timeout_s=0.5, dry_run=False)
        mcu = McuClient(config)
        mcu.open()
        print(f">>> MCU connected: {args.port} @ {args.baud}")
    else:
        print(">>> DRY-RUN mode (add --live to control the car)")
    print()

    try:
        if args.scenario == "all":
            for name in ["none", "center", "left", "right", "close", "chase"]:
                steps = SCENARIOS[name]
                print(f"===== Scenario: {name} =====")
                for _ in range(args.repeat):
                    run_scenario(planner, mcu, steps, delay=0.5, live=args.live)
                print()
        else:
            steps = SCENARIOS[args.scenario]
            print(f"===== Scenario: {args.scenario} (repeat={args.repeat}) =====")
            for _ in range(args.repeat):
                run_scenario(planner, mcu, steps, delay=1.0, live=args.live)

    finally:
        if mcu:
            try:
                mcu.send_text("STOP")
                print(">>> STOP sent to MCU")
            finally:
                mcu.close()

    print("=== Simulation finished ===")


if __name__ == "__main__":
    main()