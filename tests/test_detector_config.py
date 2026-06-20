import tempfile
import unittest
from pathlib import Path

from RaspberryPi.vision.config import VisionConfig, YoloConfig
from RaspberryPi.vision.detector import NullDetector, create_detector


class DetectorConfigTest(unittest.TestCase):
    def test_none_detector(self):
        detector = create_detector(VisionConfig(detector="none"))
        self.assertIsInstance(detector, NullDetector)

    def test_yolo_missing_model_has_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing_model"
            config = VisionConfig(detector="yolo", yolo=YoloConfig(model_path=str(missing)))
            with self.assertRaises(FileNotFoundError) as ctx:
                create_detector(config)
            self.assertIn("YOLO model path does not exist", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
