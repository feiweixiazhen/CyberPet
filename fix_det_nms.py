import re
path = "D:/CyberPet/Detect/RaspberryPi/vision/detector.py"
with open(path, encoding="utf-8") as f:
    src = f.read()
old = '    def open(self):\n        try:\n            from picamera2.devices.hailo import Hailo\n        except ImportError as exc:\n            raise RuntimeError("picamera2 with Hailo support required") from exc\n        self._hailo = Hailo(str(self.config.hef_path))'
new = '    def open(self):\n        try:\n            from picamera2.devices.hailo import Hailo\n            from hailo_platform import FormatType\n        except ImportError as exc:\n            raise RuntimeError("picamera2 with Hailo support required") from exc\n        self._hailo = Hailo(str(self.config.hef_path))\n        for name in self._hailo.infer_model.output_names:\n            o = self._hailo.infer_model.output(name)\n            o.set_nms_score_threshold(self.config.confidence_threshold)\n            o.set_nms_iou_threshold(self.config.nms_iou_threshold)\n            o.set_nms_max_proposals_per_class(self.config.max_boxes)\n        self._hailo.configured_infer_model = self._hailo.infer_model.configure()'
src = src.replace(old, new)
with open(path, "w", encoding="utf-8") as f:
    f.write(src)
print("Done")
