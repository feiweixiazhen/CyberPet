"""Unit tests for HailoYoloDetector pre/post-processing (no HailoRT hardware required)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from RaspberryPi.vision.config import HailoConfig
from RaspberryPi.vision.detector import HailoYoloDetector


class HailoPreprocessTest(unittest.TestCase):
    """Test _preprocess letterbox resize, keep HWC."""

    LABELS = ["None", "round_desk", "sofa", "brown_chair"]

    @classmethod
    def setUpClass(cls):
        cls._tmp_labels = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        )
        json.dump({"labels": cls.LABELS}, cls._tmp_labels)
        cls._tmp_labels.close()
        cls._config = HailoConfig(labels_path=cls._tmp_labels.name)

    @classmethod
    def tearDownClass(cls):
        Path(cls._tmp_labels.name).unlink(missing_ok=True)

    def setUp(self):
        self.detector = HailoYoloDetector(self._config)
        self.detector._flat_output_size = len(self.LABELS) * 501
        self.detector._stride = 501
        self.detector._max_per_class = 100

    def test_labels_loaded(self):
        self.assertEqual(self.detector._labels, ["None", "round_desk", "sofa", "brown_chair"])
        self.assertEqual(self.detector._num_classes, 4)

    def test_letterbox_640x480_to_640x640(self):
        """640x480 frame to letterbox 640x640 with padding at top/bottom."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:100, :, :] = 255
        tensor = self.detector._preprocess(frame)
        self.assertEqual(tensor.shape, (640, 640, 3))
        self.assertEqual(tensor.dtype, np.uint8)
        self.assertEqual(tensor[0, 0, 0], 114)

    def test_letterbox_320x640_to_640x640(self):
        """320x640 frame to letterbox 640x640 with padding at top/bottom."""
        frame = np.zeros((320, 640, 3), dtype=np.uint8)
        tensor = self.detector._preprocess(frame)
        self.assertEqual(tensor.shape, (640, 640, 3))
        self.assertEqual(tensor.dtype, np.uint8)
        self.assertEqual(tensor[0, 0, 0], 114)

    def test_letterbox_bgr_to_rgb(self):
        """Letterbox preserves pixel values (camera already outputs RGB)."""
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[0, 0, :] = [255, 0, 0]
        tensor = self.detector._preprocess(frame)
        h, w = frame.shape[:2]
        scale = min(640 / w, 640 / h)
        new_h, new_w = int(h * scale), int(w * scale)
        dh, dw = 640 - new_h, 640 - new_w
        top, left = dh // 2, dw // 2
        self.assertEqual(int(tensor[top, left, 0]), 255)
        self.assertEqual(int(tensor[top, left, 2]), 0)

    def test_letterbox_preserves_aspect_ratio(self):
        """Letterbox does not stretch the image."""
        frame = np.ones((200, 400, 3), dtype=np.uint8) * 50
        frame[50:150, 100:300, :] = 200
        tensor = self.detector._preprocess(frame)
        self.assertEqual(tensor.shape, (640, 640, 3))
        self.assertEqual(tensor[0, 0, 0], 114)
        self.assertEqual(tensor[639, 0, 0], 114)


class HailoPostProcessTest(unittest.TestCase):
    """Test _postprocess_flat for the flat NMS buffer format."""

    LABELS = ["None", "round_desk", "sofa", "brown_chair"]
    NUM_CLASSES = 4
    STRIDE = 501
    MAX_PER = 100
    FLAT_SIZE = NUM_CLASSES * STRIDE

    @classmethod
    def setUpClass(cls):
        cls._tmp_labels = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        )
        json.dump({"labels": cls.LABELS}, cls._tmp_labels)
        cls._tmp_labels.close()
        cls._config = HailoConfig(
            labels_path=cls._tmp_labels.name,
            confidence_threshold=0.5,
        )

    @classmethod
    def tearDownClass(cls):
        Path(cls._tmp_labels.name).unlink(missing_ok=True)

    def setUp(self):
        self.detector = HailoYoloDetector(self._config)
        self.detector._num_classes = self.NUM_CLASSES
        self.detector._labels = self.LABELS
        self.detector._flat_output_size = self.FLAT_SIZE
        self.detector._stride = self.STRIDE
        self.detector._max_per_class = self.MAX_PER

    def _make_empty_flat(self):
        return np.zeros(self.FLAT_SIZE, dtype=np.float32)

    def test_empty_output_returns_empty(self):
        data = self._make_empty_flat()
        detections = self.detector._postprocess_flat(data)
        self.assertEqual(len(detections), 0)

    def test_single_detection_parsed(self):
        data = self._make_empty_flat()
        # Class 1 (index 1 = round_desk): count=1, then [conf, x1, y1, x2, y2]
        stride = self.STRIDE
        data[stride * 1] = 1.0  # count
        data[stride * 1 + 1] = 0.9   # confidence
        data[stride * 1 + 2] = 64.0   # x1
        data[stride * 1 + 3] = 128.0  # y1
        data[stride * 1 + 4] = 320.0  # x2
        data[stride * 1 + 5] = 384.0  # y2
        detections = self.detector._postprocess_flat(data)
        self.assertEqual(len(detections), 1)
        d = detections[0]
        self.assertEqual(d.label, "round_desk")
        self.assertAlmostEqual(d.confidence, 0.9)
        self.assertEqual(d.bbox, (64, 128, 256, 256))

    def test_filters_by_confidence(self):
        data = self._make_empty_flat()
        stride = self.STRIDE
        # Class 2 (sofa): first det below threshold, second det above
        data[stride * 2] = 2.0
        data[stride * 2 + 1] = 0.1      # conf too low
        data[stride * 2 + 2] = 0.0
        data[stride * 2 + 3] = 0.0
        data[stride * 2 + 4] = 10.0
        data[stride * 2 + 5] = 10.0
        data[stride * 2 + 6] = 0.95     # conf good
        data[stride * 2 + 7] = 128.0
        data[stride * 2 + 8] = 128.0
        data[stride * 2 + 9] = 256.0
        data[stride * 2 + 10] = 320.0
        detections = self.detector._postprocess_flat(data)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].label, "sofa")
        self.assertAlmostEqual(detections[0].confidence, 0.95)

    def test_all_classes_parsed(self):
        data = self._make_empty_flat()
        stride = self.STRIDE
        for ci in range(4):
            data[stride * ci] = 1.0
            data[stride * ci + 1] = 0.9
            data[stride * ci + 2] = float(ci * 50)
            data[stride * ci + 3] = float(ci * 50)
            data[stride * ci + 4] = float(ci * 50 + 100)
            data[stride * ci + 5] = float(ci * 50 + 100)
        detections = self.detector._postprocess_flat(data)
        self.assertEqual(len(detections), 4)

    def test_rejects_invalid_coordinates(self):
        data = self._make_empty_flat()
        stride = self.STRIDE
        # Class 3: both detections invalid
        data[stride * 3] = 2.0
        data[stride * 3 + 1] = 0.9
        data[stride * 3 + 2] = -1.0   # x1 negative
        data[stride * 3 + 3] = 0.0
        data[stride * 3 + 4] = 100.0
        data[stride * 3 + 5] = 100.0
        data[stride * 3 + 6] = 0.9
        data[stride * 3 + 7] = 0.0
        data[stride * 3 + 8] = 0.0
        data[stride * 3 + 9] = 0.0   # x2 == x1
        data[stride * 3 + 10] = 100.0
        detections = self.detector._postprocess_flat(data)
        self.assertEqual(len(detections), 0)

    def test_multiple_detections_per_class(self):
        data = self._make_empty_flat()
        stride = self.STRIDE
        data[stride * 2] = 2.0
        data[stride * 2 + 1] = 0.9
        data[stride * 2 + 2] = 10.0
        data[stride * 2 + 3] = 10.0
        data[stride * 2 + 4] = 50.0
        data[stride * 2 + 5] = 50.0
        data[stride * 2 + 6] = 0.85
        data[stride * 2 + 7] = 100.0
        data[stride * 2 + 8] = 100.0
        data[stride * 2 + 9] = 200.0
        data[stride * 2 + 10] = 200.0
        detections = self.detector._postprocess_flat(data)
        self.assertEqual(len(detections), 2)

    def test_none_class_included(self):
        data = self._make_empty_flat()
        stride = self.STRIDE
        data[stride * 0] = 1.0  # Class 0 (None)
        data[stride * 0 + 1] = 0.9
        data[stride * 0 + 2] = 0.0
        data[stride * 0 + 3] = 0.0
        data[stride * 0 + 4] = 100.0
        data[stride * 0 + 5] = 100.0
        detections = self.detector._postprocess_flat(data)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].label, "None")

    def test_config_from_json(self):
        from RaspberryPi.vision.config import load_config
        cfg_data = {
            "detector": "hailo",
            "hailo": {
                "hef_path": "/home/pi/model.hef",
                "confidence_threshold": 0.7,
            },
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(cfg_data, f)
            cfg_path = f.name
        config = load_config(cfg_path)
        self.assertEqual(config.detector, "hailo")
        self.assertEqual(config.hailo.hef_path, "/home/pi/model.hef")
        self.assertEqual(config.hailo.confidence_threshold, 0.7)
        Path(cfg_path).unlink(missing_ok=True)

    def test_fallback_old_format(self):
        """_postprocess_flat handles list-of-arrays format gracefully."""
        raw = [np.zeros((0, 5), dtype=np.float32) for _ in range(4)]
        raw[2] = np.array([[0.9, 10.0, 20.0, 100.0, 120.0]], dtype=np.float32)
        detections = self.detector._postprocess_flat(raw)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].label, "sofa")


class HailoUdpParseTest(unittest.TestCase):
    """Test UDP binary packet parsing (no hardware required)."""

    def setUp(self):
        self.config = HailoConfig(
            labels_path=HailoPreprocessTest._tmp_labels.name,
        )
        self.detector = HailoRpicamDetector(self.config)

    def _make_packet(self, x=10, y=20, w=100, h=200, name="person", conf=0.85):
        """Build a 280-byte UDP binary detection packet."""
        import struct
        data = bytearray()
        # Start delimiter
        data += struct.pack('<I', 0xDDCCBBAA)
        # x, y, width, height
        data += struct.pack('<iiii', x, y, w, h)
        # name_length byte
        data.append(255)
        # name (255 bytes, null-terminated)
        name_bytes = name.encode('utf-8')
        name_padded = name_bytes + b'\x00' + b'\x00' * (254 - len(name_bytes))
        data += name_padded
        # confidence
        data += struct.pack('<f', conf)
        return bytes(data)

    def test_parse_single_detection(self):
        data = self._make_packet()
        detections = self.detector.detect_from_bytes(data)
        self.assertEqual(len(detections), 1)
        d = detections[0]
        self.assertEqual(d.label, "person")
        self.assertAlmostEqual(d.confidence, 0.85)
        self.assertEqual(d.bbox, (10, 20, 100, 200))

    def test_parse_invalid_delimiter(self):
        data = bytearray(self._make_packet())
        import struct
        struct.pack_into('<I', data, 0, 0x12345678)  # wrong delimiter
        detections = self.detector.detect_from_bytes(bytes(data))
        self.assertEqual(len(detections), 0)

    def test_parse_short_packet(self):
        data = b'\x00' * 100  # too short
        detections = self.detector.detect_from_bytes(data)
        self.assertEqual(len(detections), 0)

    def test_parse_empty_name(self):
        data = self._make_packet(name="")
        detections = self.detector.detect_from_bytes(data)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].label, "")

    def test_parse_zero_confidence(self):
        data = self._make_packet(conf=0.0)
        detections = self.detector.detect_from_bytes(data)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].confidence, 0.0)

    def test_parse_multiple_detections(self):
        p1 = self._make_packet(x=10, y=10, w=50, h=50, name="person")
        p2 = self._make_packet(x=100, y=100, w=200, h=300, name="car")
        # Simulate two separate packets (in practice they arrive separately)
        dets1 = self.detector.detect_from_bytes(p1)
        dets2 = self.detector.detect_from_bytes(p2)
        self.assertEqual(len(dets1), 1)
        self.assertEqual(len(dets2), 1)
        self.assertEqual(dets1[0].label, "person")
        self.assertEqual(dets2[0].label, "car")

    def test_camera_managed_property(self):
        self.assertTrue(self.detector.camera_managed)

if __name__ == "__main__":
    unittest.main()
