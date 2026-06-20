import unittest

from RaspberryPi.vision.config import PlannerConfig
from RaspberryPi.vision.events import Detection, MotionCommand, VisionEvent
from RaspberryPi.vision.motion_planner import MotionPlanner


class MotionPlannerTest(unittest.TestCase):
    def make_event(self, bbox):
        detections = [] if bbox is None else [Detection("person", 1.0, bbox)]
        return VisionEvent.from_detections(640, 480, detections)

    def test_no_target_stops(self):
        planner = MotionPlanner(PlannerConfig(candidate_frames=1))
        result = planner.plan(self.make_event(None))
        self.assertEqual(result.command.kind, "STOP")
        self.assertTrue(result.should_send)

    def test_left_target_turns_left(self):
        planner = MotionPlanner(PlannerConfig(candidate_frames=1))
        result = planner.plan(self.make_event((20, 120, 120, 220)))
        self.assertEqual(result.command.kind, "TURN_LEFT")

    def test_right_target_turns_right(self):
        planner = MotionPlanner(PlannerConfig(candidate_frames=1))
        result = planner.plan(self.make_event((500, 120, 100, 220)))
        self.assertEqual(result.command.kind, "TURN_RIGHT")

    def test_center_target_moves_forward(self):
        planner = MotionPlanner(PlannerConfig(candidate_frames=1))
        result = planner.plan(self.make_event((270, 120, 100, 220)))
        self.assertEqual(result.command.kind, "FORWARD")

    def test_close_target_stops(self):
        planner = MotionPlanner(PlannerConfig(candidate_frames=1))
        result = planner.plan(self.make_event((80, 40, 520, 440)))
        self.assertEqual(result.command.kind, "STOP")

    def test_command_format(self):
        self.assertEqual(MotionCommand("STOP").to_mcu_text(), "STOP")
        self.assertEqual(MotionCommand("FORWARD", speed=120).to_mcu_text(), "FORWARD 120")
        self.assertEqual(MotionCommand("TURN_LEFT", speed=120, ratio=55).to_mcu_text(), "TURN_LEFT 120 55")


if __name__ == "__main__":
    unittest.main()
