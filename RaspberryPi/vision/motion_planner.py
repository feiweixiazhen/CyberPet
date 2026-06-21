from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

from .config import PlannerConfig
from .events import Detection, MotionCommand, VisionEvent


class TrackerState(str, Enum):
    IDLE = "idle"
    CANDIDATE = "candidate"
    TRACKING = "tracking"
    LOST = "lost"
    MANUAL_STOP = "manual_stop"


@dataclass
class PlannerResult:
    command: MotionCommand
    should_send: bool
    state: TrackerState


class MotionPlanner:
    def __init__(self, config: PlannerConfig) -> None:
        self.config = config
        self.state = TrackerState.IDLE
        self._candidate_count = 0
        self._last_seen_s = 0.0
        self._last_sent_s = 0.0
        self._last_command: MotionCommand | None = None
        self._smoothed_center: float | None = None

    def plan(self, event: VisionEvent) -> PlannerResult:
        now = time.monotonic()
        target = self._select_target(event.detections, self.config.target_label)

        if target is None:
            if self.state == TrackerState.TRACKING and now - self._last_seen_s < self.config.target_lost_timeout_s:
                command = MotionCommand("STOP", reason="target temporarily lost")
                return self._result(command, True)
            self.state = TrackerState.LOST if self.state == TrackerState.TRACKING else TrackerState.IDLE
            self._candidate_count = 0
            self._smoothed_center = None
            return self._result(MotionCommand("STOP", reason="no target"), True)

        self._last_seen_s = now
        self._candidate_count += 1
        if self._candidate_count < self.config.candidate_frames:
            self.state = TrackerState.CANDIDATE
            return self._result(MotionCommand("STOP", reason="confirming target"), True)

        self.state = TrackerState.TRACKING
        area_ratio = target.area / max(1, event.frame_width * event.frame_height)
        if area_ratio >= self.config.too_close_area_ratio:
            return self._result(MotionCommand("STOP", reason="target too close"), True)

        center = target.center_x / max(1, event.frame_width)
        self._smoothed_center = self._smooth(center)
        offset = self._smoothed_center - 0.5
        speed = self._clamp_speed(self.config.speed)

        if offset < -self.config.center_deadband:
            command = MotionCommand("TURN_LEFT", speed=speed, ratio=self.config.turn_ratio, reason="target left")
        elif offset > self.config.center_deadband:
            command = MotionCommand("TURN_RIGHT", speed=speed, ratio=self.config.turn_ratio, reason="target right")
        else:
            command = MotionCommand("FORWARD", speed=speed, reason="target centered")

        return self._result(command, self._should_send(command, now))

    def _result(self, command: MotionCommand, should_send: bool) -> PlannerResult:
        if command.kind == "STOP":
            should_send = self._last_command != command or should_send
        if should_send:
            self._last_command = command
            self._last_sent_s = time.monotonic()
        return PlannerResult(command=command, should_send=should_send, state=self.state)

    def _should_send(self, command: MotionCommand, now: float) -> bool:
        if command.kind == "STOP":
            return True
        if self._last_command != command:
            return True
        return now - self._last_sent_s >= self.config.command_interval_s

    def _smooth(self, center: float) -> float:
        if self._smoothed_center is None:
            return center
        alpha = self.config.smoothing_alpha
        return alpha * center + (1.0 - alpha) * self._smoothed_center

    def _clamp_speed(self, speed: int) -> int:
        return max(self.config.min_speed, min(self.config.max_speed, speed))

    @staticmethod
    def _select_target(detections: list[Detection], target_label: str = "") -> Detection | None:
        if target_label:
            matched = [d for d in detections if d.label == target_label]
        else:
            matched = detections
        if not matched:
            return None
        return max(matched, key=lambda item: item.area)
