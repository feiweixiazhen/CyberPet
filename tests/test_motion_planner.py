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


    def test_default_target_label_selects_largest(self):
        """With target_label="", pick the largest detection regardless of label."""
        detections = [
            Detection("sofa", 0.9, (10, 10, 50, 50)),     # area=2500
            Detection("person", 0.8, (100, 100, 200, 200)),  # area=40000
        ]
        planner = MotionPlanner(PlannerConfig(candidate_frames=1, target_label=""))
        event = VisionEvent.from_detections(640, 480, detections)
        result = planner.plan(event)
        # person has larger area → selected
        # person center_x=100+100=200, offset=200/640-0.5=-0.1875 < -0.16 → TURN_LEFT
        self.assertEqual(result.command.kind, "TURN_LEFT")

    def test_target_label_sofa_filters(self):
        """With target_label="sofa", only sofa detections count."""
        detections = [
            Detection("person", 0.9, (10, 10, 50, 50)),
            Detection("sofa", 0.85, (300, 200, 40, 60)),  # area=2400, center_x=320
        ]
        planner = MotionPlanner(PlannerConfig(candidate_frames=1, target_label="sofa"))
        event = VisionEvent.from_detections(640, 480, detections)
        result = planner.plan(event)
        # sofa center_x=320, offset=0 → inside deadband → FORWARD
        self.assertEqual(result.command.kind, "FORWARD")

    def test_target_label_no_match_stops(self):
        """With target_label="tv" and no tv detection, should STOP."""
        detections = [Detection("sofa", 0.9, (10, 10, 100, 100))]
        planner = MotionPlanner(PlannerConfig(candidate_frames=1, target_label="tv"))
        event = VisionEvent.from_detections(640, 480, detections)
        result = planner.plan(event)
        self.assertEqual(result.command.kind, "STOP")

    def test_mixed_labels_picks_largest_without_target(self):
        """Without target_label, largest detection (any label) is selected."""
        detections = [
            Detection("cabinet", 0.7, (0, 0, 640, 480)),  # very large
            Detection("sofa", 0.9, (10, 10, 30, 30)),
        ]
        planner = MotionPlanner(PlannerConfig(candidate_frames=1, target_label=""))
        event = VisionEvent.from_detections(640, 480, detections)
        result = planner.plan(event)
        # cabinet is huge → too close → STOP
        self.assertEqual(result.command.kind, "STOP")

if __name__ == "__main__":
    unittest.main()
