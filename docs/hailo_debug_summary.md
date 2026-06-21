# Hailo HEF YOLO 检测管道调试总结

## 调试背景

在树莓派 5 + Hailo-8L AI Kit 上部署 YOLOv8n（HEF 格式）视觉检测管道，从最初的 `hailort` 导入失败到最后成功运行，共经历 **4 轮架构迭代**。

## 架构演进：4 次迭代

### Iteration 1：错误假设（import hailort）

```mermaid
flowchart LR
    subgraph "假设"
        A["pip install hailort"] --> B["import hailort"]
        B --> C["hailort.HEF.from_file()"]
        C --> D["hailort.Device()"]
    end
    style A fill:#f88
    style B fill:#f88
    style C fill:#f88
    style D fill:#f88
```

**问题**：HailoRT 4.23.0 的 Python 包名是 `hailo_platform`，不是 `hailort`。`pip install hailort` 安装的是 `hailo_platform` 包。

---

### Iteration 2：hailo_platform 低级 API（HEF + Device + ConfigureParams）

```mermaid
flowchart LR
    subgraph "尝试1"
        A["from hailo_platform import HEF, Device, ConfigureParams"]
        B["HEF.from_file() ❌ — HEF 没有 from_file 方法"]
    end
    subgraph "尝试2"
        C["HEF(path) ✅ — 构造器直接接受路径"]
        D["Device() ✅ — 创建成功"]
        E["ConfigureParams.create_from_hef() ✅"]
    end
    subgraph "尝试3"
        F["Device 没有 configure() 方法 ❌"]
        G["VDevice.configure() ✅ — 正确 API 在 VDevice 上"]
    end
    A --> B
    C --> D --> E --> F --> G
    style B fill:#f88
    style F fill:#f88
```

---

### Iteration 3：InferModel API（VDevice + InferModel + ConfiguredInferModel）

```mermaid
flowchart TB
    subgraph "低级 API 逐个排错"
        A["VDevice() ✅"]
        B["create_infer_model(hef_path) ✅"]
        C["set_batch_size(1) ✅"]
        D["model.configure() ✅ → ConfiguredInferModel"]
        E["cfg.activate() ❌ 返回 None"]
        F["with cfg:  ✅ 上下文管理器"]
        G["cfg.run(bindings) ❌ 需要 list"]
        H["cfg.run([bindings]) ❌ HAILO_STREAM_NOT_ACTIVATED"]
        I["cfg.manual_activate + run + deactivate ❌ 输出全 0"]
    end
    A --> B --> C --> D --> E --> F --> G --> H --> I
    style E fill:#f88
    style G fill:#f88
    style H fill:#f88
    style I fill:#f88
```

**卡点**：`ConfiguredInferModel` 的 `run()` 始终输出全零，且伴随 `HAILO_STREAM_NOT_ACTIVATED` 错误和 `Bus error`/`Segmentation fault`。

---

### Iteration 4：picamera2 官方封装 ✅

```mermaid
flowchart LR
    subgraph "发现官方封装"
        A["find /usr -name '*.py' -path '*hailo*'"]
        B["→ /usr/lib/python3/dist-packages/picamera2/devices/hailo/hailo.py"]
        C["from picamera2.devices.hailo import Hailo"]
    end
    subgraph "API 探明"
        D["Hailo(hef_path)   ✅"]
        E["h.describe() → 输出格式 (10, 5, 100)"]
        F["h.run(frame)  ✅ → list[ndarray]"]
    end
    subgraph "输出格式"
        G["list 长度 = 类别数（含 None）"]
        H["每个元素 shape (n_detections, 5)"]
        I["每行: [conf, x1, y1, x2, y2]"]
    end
    A --> B --> C --> D --> E --> F
    F --> G --> H --> I
    style A fill:#9f9
    style B fill:#9f9
    style C fill:#9f9
    style E fill:#9f9
    style F fill:#9f9
```

---

## 最终探测器架构

```mermaid
flowchart TD
    subgraph "HailoYoloDetector"
        A["_preprocess(frame)"]
        B["self._hailo.run(input_tensor)"]
        C["_postprocess(raw_output)"]
    end
    subgraph "预处理"
        D["Camera frame (640x480 BGR)"]
        E["Letterbox → 640x640"]
        F["BGR → RGB"]
        G["→ (640, 640, 3) uint8"]
    end
    subgraph "Hailo 推理"
        H["picamera2.devices.hailo.Hailo"]
        I["InferModel 配置"]
        J["NMS 后处理"]
    end
    subgraph "后处理"
        K["list[10 x ndarray]"]
        L["每类数组 shape (n, 5)"]
        M["[conf, x1, y1, x2, y2]"]
        N["→ list[Detection]"]
    end
    D --> E --> F --> G
    G --> A --> B
    B --> H --> I --> J --> K
    K --> L --> M --> N --> C
    style H fill:#9f9
    style I fill:#9f9
    style K fill:#9f9
    style M fill:#9f9
```

---

## 关键发现总结

```mermaid
flowchart LR
    subgraph "错误用法（已废弃）"
        A["import hailort"]
        B["hailort.HEF.from_file()"]
        C["hailort.Device()"]
        D["ConfigureParams.create_from_hef()"]
        E["InferModel + run_async/callback"]
        style A fill:#f88
        style B fill:#f88
        style C fill:#f88
        style D fill:#f88
        style E fill:#f88
    end
    subgraph "正确用法（最终版）"
        F["from picamera2.devices.hailo import Hailo"]
        G["Hailo(hef_path)"]
        H["h.run(frame) → list[ndarray]"]
        style F fill:#9f9
        style G fill:#9f9
        style H fill:#9f9
    end
```

## 修改的文件

| 文件 | 改动内容 |
|---|---|
| `RaspberryPi/vision/config.py` | 新增 `HailoConfig` dataclass；`VisionConfig` 增加 `hailo` 字段，默认 `detector="hailo"`；`PlannerConfig` 增加 `target_label` 字段 |
| `RaspberryPi/vision/detector.py` | 新增 `HailoYoloDetector`，基于 `picamera2.devices.hailo.Hailo` 官方封装；letterbox 预处理 + list-of-arrays 后处理 |
| `RaspberryPi/vision/motion_planner.py` | `_select_person()` → `_select_target()`，支持可配置 `target_label` |
| `RaspberryPi/vision/service.py` | 新增 `--backend` 命令行参数（opencv/picamera2） |
| `RaspberryPi/vision_config.example.json` | 更新为 `detector: "hailo"` 默认配置 |
| `tests/test_hailo_pipeline.py` | **新文件**，Hailo 预处理/后处理单元测试 |
| `tests/test_motion_planner.py` | 新增 `target_label` 相关测试 |

## 数据流（最终版）

```text
Camera (picamera2)
    │ 640x480 RGB
    ▼
letterbox → 640x640 → BGR→RGB
    │ (640, 640, 3) uint8
    ▼
Hailo.run(frame)
    │ Hailo-8L 硬件推理 + NMS
    ▼
list[10 x ndarray]  ← 每个类别一个数组
    │ 每个 shape (n, 5) = [conf, x1, y1, x2, y2]
    ▼
_postprocess() → list[Detection]
    │ 过滤置信度、无效坐标
    ▼
MotionPlanner.plan()
    │ target_label 可选
    ▼
McuClient → STM32
```
