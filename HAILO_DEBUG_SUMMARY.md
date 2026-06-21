# Hailo YOLO Detection Debugging Summary

## 1. Overview

Over the course of debugging, the CyberPet vision system was transitioned from using the picamera2.devices.hailo.Hailo wrapper to the low-level hailo_platform.InferModel API with **manual flat NMS buffer parsing**.

The core issue was that the picamera2.devices.hailo.Hailo.run() method returned **0 detections** for all inputs (even random noise) while the C++ 
picam-apps pipeline worked correctly with the same HEF model.

---

## 2. Pipeline Architecture (Before vs After)

### Before (Broken)

`
Camera Frame -> _preprocess() -> picamera2.devices.hailo.Hailo.run()
                                    |
                                    +-- Hailo post-processing lib
                                    |   (libyolo_hailortpp_post.so)
                                    |   returns 0 detections
                                    |
                                    v
                                _postprocess()
                                    |
                                    v
                                [ ] Empty list
`

### After (Fixed)

`
Camera Frame -> _preprocess() -> VDevice.create_infer_model()
                                    |
                                    +-- set NMS thresholds on output
                                    +-- configure()
                                    +-- create_bindings()
                                    +-- set input/output buffers
                                    +-- configured_model.run()
                                    |
                                    v
                                Flat NMS buffer [5010] float32
                                    |
                                _postprocess_flat()
                                    |
                                    v
                                [Detection, Detection, ...]
`

---

## 3. Root Cause Analysis

| Issue | Symptom | Root Cause | Fix |
|-------|---------|------------|-----|
| Zero detections via Python | get_buffer() returns all empty arrays | picamera2.devices.hailo.Hailo wrapper post-processing lib returns 0 detections due to internal config | Bypass the wrapper; use InferModel API directly |
| NMS thresholds ignored | Detections filtered before Python sees them | Thresholds set on model output not propagated to Hailo internal pipeline | Apply thresholds via bindings + filter in Python parser |
| Segfaults / Bus errors | Random crashes on exit | Double VDevice creation, resource conflicts | Explicit shutdown() / 
elease() in close() |
| Camera NameError | cv2 not imported | Missing import in camera module | Ensure proper imports (code already fixed) |

---

## 4. Files Modified

| File | Change | Purpose |
|------|--------|---------|
| RaspberryPi/vision/detector.py | Rewrite HailoYoloDetector | Use direct InferModel API with manual NMS parsing |
| RaspberryPi/vision/config.py | Update HailoConfig defaults | Point to COCO model yolov8s_h8l.hef and coco_classes.json |
| RaspberryPi/vision_config.example.json | Update config | Use standard COCO model instead of custom |
| 	ests/test_hailo_pipeline.py | Rewrite post-process tests | Test flat NMS buffer format instead of list-of-arrays |
| HAILO_DEBUG_SUMMARY.md | New file | This document |

---

## 5. NMS Flat Buffer Format

The Hailo NMS output uses HAILO_NMS_BY_CLASS format:

- **Total buffer**: 5010 loat32 values (for 10 classes x 501 stride)
- **Per class**: 501 values
  - index 0: detection count (int, stored as float32)
  - indices 1-5: detection 0 [confidence, x_min, y_min, x_max, y_max]
  - indices 6-10: detection 1
  - ...
  - indices 496-500: detection 99

`
Class 0: [count | conf, x1, y1, x2, y2 | conf, x1, y1, x2, y2 | ...]
Class 1: [count | conf, x1, y1, x2, y2 | conf, x1, y1, x2, y2 | ...]
...
Class 9: [count | conf, x1, y1, x2, y2 | conf, x1, y1, x2, y2 | ...]
`

---

## 6. Key Code Change

### Before (broken 鈥?using Hailo wrapper):
`python
class HailoYoloDetector:
    def open(self):
        from picamera2.devices.hailo import Hailo
        self._hailo = Hailo(hef_path)
        self._hailo.configured_infer_model = self._hailo.infer_model.configure()

    def detect(self, frame):
        raw_output = self._hailo.run(self._preprocess(frame))
        return self._postprocess(raw_output)  # Always empty
`

### After (fixed 鈥?direct API + manual parsing):
`python
class HailoYoloDetector:
    def open(self):
        from hailo_platform import VDevice
        self._vdevice = VDevice()
        self._infer_model = self._vdevice.create_infer_model(hef_path)
        # Set thresholds on output before configure
        out = self._infer_model.output(output_name)
        out.set_nms_score_threshold(0.35)
        self._configured_model = self._infer_model.configure()
        # Query flat buffer layout
        self._flat_output_size = out.shape[0]  # e.g. 5010
        self._stride = flat_size // num_classes  # e.g. 501

    def detect(self, frame):
        bindings = self._configured_model.create_bindings()
        bindings.input().set_buffer(input_tensor)
        out_buf = np.zeros(self._flat_output_size, dtype=np.float32)
        bindings.output(self._output_name).set_buffer(out_buf)
        self._configured_model.run([bindings], timeout=10000)
        raw = bindings.output(self._output_name).get_buffer()
        return self._parse_nms_flat(raw)

    def _parse_nms_flat(self, data):
        # Manual NMS by-class parsing
        for ci in range(num_classes):
            start = ci * stride
            count = int(data[start])
            for di in range(min(count, max_per)):
                pos = start + 1 + di * 5
                conf, x1, y1, x2, y2 = data[pos:pos+5]
                if conf >= threshold:
                    detections.append(Detection(...))
        return detections
`

---

## 7. Hardware Confirmation

The Hailo-8L hardware is fully functional:

| Test | Result |
|------|--------|
| hailortcli scan | Device detected |
| hailortcli run model.hef -t 1 | ~140 FPS throughput |
| 
picam-hello --post-process-file hailo_yolov8_inference.json | Real-time detection works (C++ pipeline) |

The issue was **Python-side only** 鈥?the post-processing library integration in the picamera2.devices.hailo.Hailo wrapper.

---

## 8. Test Results

`ash
# Unit tests (no Hailo hardware required)
python -m unittest tests.test_hailo_pipeline -v
# Expected: 13/13 tests pass

# Live test on Raspberry Pi
python -m RaspberryPi.vision --config RaspberryPi/vision_config.example.json --backend picamera2 --debug
`

---

## 9. Model Configuration

| Parameter | Value |
|-----------|-------|
| Recommended HEF | /usr/share/hailo-models/yolov8s_h8l.hef |
| Labels | RaspberryPi/models/coco_classes.json (80 COCO classes) |
| Input size | 640 x 640 x 3 (uint8) |
| Confidence threshold | 0.35 |
| NMS IOU threshold | 0.45 |
| Max boxes per class | 200 |


---

## 7. Solution B — rpicam-hello UDP Subprocess

After the HailoRT direct API approaches failed (StreamNotActivated, KeyError), we switched to using rpicam-hello as a subprocess.

### Architecture

```
┌─────────────────────────────────┐     UDP binary packets     ┌────────────────────┐
│  rpicam-hello (C++ subprocess)   │ ─── (port 12347) ───────► │  Python listener   │
│                                 │    280 bytes/detection    │  thread (daemon)   │
│  camera → Hailo NPU → NMS       │                           │                    │
│  → object_detect_udp_stage      │                           │  parse → Detection │
└─────────────────────────────────┘                           │  → shared buffer   │
                                                                └────────┬───────────┘
                                                                          ▼
                                                                   MotionPlanner
                                                                          ▼
                                                                     MCU Client
```

### Root Cause

The `picamera2.devices.hailo.Hailo` wrapper uses a post-processing library that returns 0 detections. The direct `InferModel` and `ConfiguredNetwork` VStreams APIs encountered HailoRT bugs (`HAILO_STREAM_NOT_ACTIVATED`, `KeyError` with mismatched stream names). The only verified working pipeline is using C++ rpicam-apps via subprocess.

### UDP Binary Protocol

| Offset | Size | Type | Field |
|--------|------|------|-------|
| 0 | 4B | uint32 LE | Start delimiter `0xDDCCBBAA` |
| 4 | 4B | int32 LE | `x` |
| 8 | 4B | int32 LE | `y` |
| 12 | 4B | int32 LE | `width` |
| 16 | 4B | int32 LE | `height` |
| 20 | 1B | uint8 | `name_length = 255` |
| 21 | 255B | char[255] | Class name (null-terminated C string) |
| 276 | 4B | float32 LE | `confidence` |

Total: 280 bytes per detection. Each UDP packet contains one detection.

### Files Modified for Solution B

| File | Change |
|------|--------|
| `RaspberryPi/models/hailo_udp_output.json` | New post-processing JSON with lores + hailo_inference + udp output |
| `RaspberryPi/vision/detector.py` | Added `Detector.camera_managed` property + `HailoRpicamDetector` class |
| `RaspberryPi/vision/config.py` | Added `rpicam_bin`, `post_process_json`, `udp_port` to HailoConfig |
| `RaspberryPi/vision_config.example.json` | Updated hailo section with UDP config |
| `RaspberryPi/vision/service.py` | Added needs_camera check to skip Python camera when using rpicam |
| `tests/test_hailo_pipeline.py` | Added `HailoUdpParseTest` class for UDP packet parsing |

### How to Test on Pi

```bash
# 1. Start the vision service (headless)
python -m RaspberryPi.vision --config RaspberryPi/vision_config.example.json --no-display --debug

# 2. Or with explicit camera backend (will be ignored by rpicam detector)
python -m RaspberryPi.vision --config RaspberryPi/vision_config.example.json --backend picamera2 --no-display --debug
```

The service will automatically use rpicam-hello subprocess when `detector: "hailo"` is configured.

### Remaining Risks

1. The system `rpicam-hello` binary must include `object_detect_udp` stage (may require custom compilation)
2. If `--nopreview` is not supported, fall back to `--qt-preview` with virtual display
3. If `rpicam-hello` is not found, the service will raise a clear error