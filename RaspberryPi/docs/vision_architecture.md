# Cyber Pet 视觉模块详细架构与 YOLO 接入说明书

## 1. 先把一句话讲清楚

摄像头负责把现实世界变成一帧一帧的图像；OpenCV 或 Picamera2 负责把这些图像读进 Python；YOLO 负责识别图像里有什么；运动规划模块把识别结果变成 `STOP`、`FORWARD 120`、`TURN_LEFT 120 55` 这类 MCU 能执行的命令。

OpenCV 不是 YOLO 的替代品。OpenCV 更像“图像搬运和调试工具”，YOLO 才是“目标识别模型”。

官方参考：

- [Raspberry Pi Camera Software](https://www.raspberrypi.com/documentation/computers/camera_software.html)
- [Ultralytics Raspberry Pi Guide](https://docs.ultralytics.com/guides/raspberry-pi/)
- [Ultralytics Train Mode](https://docs.ultralytics.com/modes/train/)
- [Ultralytics CLI](https://docs.ultralytics.com/usage/cli/)

## 2. 总体软件框图

```mermaid
flowchart TD
    A["摄像头硬件<br/>CSI Camera / USB Camera"] --> B["图像采集层<br/>Picamera2 或 OpenCV VideoCapture"]
    B --> C["OpenCV 预处理<br/>resize / BGR-RGB / FPS / debug frame"]
    C --> D["YOLO 推理层<br/>person / hand / umbrella / bag / obstacle"]
    D --> E["视觉事件<br/>vision/detections JSON"]
    E --> F["运动规划<br/>目标居中 / 丢失 / 过近 / 左右偏移"]
    F --> G["MCU 串口客户端<br/>115200 8N1, CRLF"]
    G --> H["STM32 MCU<br/>CarCtrl_ProcessCommand"]
    H --> I["万向轮底盘<br/>电机 PWM + 方向控制"]

    E --> J["AI Pet 子系统<br/>提醒、聊天上下文"]
    E --> K["避障 / 跟随 / 手势子系统"]
```

## 3. 当前项目代码位置

```text
D:/CyberPet/Detect
├─ MCU/
│  ├─ main.c
│  ├─ Device/CarCtrl.c
│  └─ Hardware/usart.c
└─ RaspberryPi/
   ├─ README.md
   ├─ requirements.txt
   ├─ vision_config.example.json
   └─ vision/
      ├─ camera.py
      ├─ detector.py
      ├─ service.py
      ├─ motion_planner.py
      └─ mcu_client.py
```

当前已经支持三种 detector：

- `none`：不识别任何目标，用于测试服务主流程。
- `hog`：OpenCV 自带人体检测，开箱可跑，但效果有限。
- `yolo`：加载 Ultralytics YOLO 模型，用于正式目标检测。

## 4. 图像是怎么从摄像头进入 YOLO 的

```mermaid
flowchart TD
    A["摄像头"] --> B{"camera.backend"}
    B -->|"opencv"| C["OpenCV VideoCapture(index)"]
    B -->|"picamera2"| D["Picamera2 capture_array()"]
    C --> E["frame: numpy array"]
    D --> E
    E --> F["可选 OpenCV 处理<br/>显示、画框、尺寸控制"]
    F --> G{"detector"}
    G -->|"hog"| H["HOGPersonDetector.detect(frame)"]
    G -->|"yolo"| I["YoloDetector.detect(frame)"]
    G -->|"none"| J["NullDetector.detect(frame)"]
    H --> K["统一 Detection 列表"]
    I --> K
    J --> K
```

YOLO 输入的就是这一帧 `frame`。在 Python 里它通常是一个 `numpy array`，可以理解成一张已经读到内存里的图片。

## 5. YOLO 识别后输出什么

YOLO 会输出目标类别、置信度和目标框。项目里统一转换成：

```json
{
  "label": "person",
  "confidence": 0.86,
  "bbox": [220, 90, 160, 310]
}
```

字段意思：

- `label`：识别类别，例如 `person`、`hand`、`umbrella`。
- `confidence`：置信度，越接近 1 越可信。
- `bbox`：目标框，格式是 `[x, y, width, height]`。

## 6. 视觉事件示例

视觉服务每帧输出一行 JSON，后续可以被 AI Pet、跟随、避障模块订阅：

```json
{
  "topic": "vision/detections",
  "timestamp": 1780000000.123,
  "source": "vision_service",
  "frame_width": 640,
  "frame_height": 480,
  "detections": [
    {
      "label": "person",
      "confidence": 0.86,
      "bbox": [220, 90, 160, 310]
    },
    {
      "label": "umbrella",
      "confidence": 0.72,
      "bbox": [420, 130, 80, 220]
    }
  ]
}
```

## 7. 运动决策逻辑

```mermaid
flowchart TD
    A["收到 vision/detections"] --> B{"有没有 person?"}
    B -->|"没有"| C["STOP"]
    B -->|"有"| D["选择面积最大的人"]
    D --> E{"目标是否太近?"}
    E -->|"是"| C
    E -->|"否"| F{"目标中心在哪里?"}
    F -->|"偏左"| G["TURN_LEFT 120 55"]
    F -->|"偏右"| H["TURN_RIGHT 120 55"]
    F -->|"居中"| I["FORWARD 120"]
    C --> J["McuClient 发送 STOP\\r\\n"]
    G --> K["McuClient 发送 TURN_LEFT\\r\\n"]
    H --> L["McuClient 发送 TURN_RIGHT\\r\\n"]
    I --> M["McuClient 发送 FORWARD\\r\\n"]
```

MCU 不知道摄像头和 YOLO 的存在，它只接收串口文本命令。

## 8. 硬件环境怎么配

推荐第一阶段硬件：

```mermaid
flowchart LR
    A["树莓派 5"] --> B["USB 摄像头<br/>开发最简单"]
    A --> C["CSI 摄像头<br/>最终上车推荐"]
    A --> D["STM32F4 MCU"]
    D --> E["电机驱动"]
    E --> F["四个万向轮电机"]
    A --> G["激光雷达<br/>第二阶段接入"]
```

建议顺序：

1. 先用 USB 摄像头跑通 `camera.backend=opencv`。
2. 再接 MCU，打开 `--live-mcu`。
3. 最后换 CSI 摄像头，使用 `camera.backend=picamera2`。

## 9. 依赖怎么装

PC 或普通 USB 摄像头开发：

```bash
cd D:/CyberPet/Detect
python -m venv .venv
.venv/Scripts/activate
pip install -r RaspberryPi/requirements.txt
```

树莓派上使用 USB 摄像头：

```bash
cd ~/CyberPet/Detect
python3 -m venv .venv
source .venv/bin/activate
pip install -r RaspberryPi/requirements.txt
```

树莓派上使用 CSI 摄像头：

```bash
sudo apt update
sudo apt install -y python3-picamera2
```

`python3-picamera2` 建议用系统包安装，不放进 `requirements.txt`。

## 10. 怎么启动

Dry-run 调试，不控制小车：

```bash
python -m RaspberryPi.vision --config RaspberryPi/vision_config.example.json --debug
```

无屏幕运行：

```bash
python -m RaspberryPi.vision --config RaspberryPi/vision_config.example.json --no-display
```

连接真实 MCU：

```bash
python -m RaspberryPi.vision --config RaspberryPi/vision_config.example.json --serial-port /dev/ttyAMA0 --live-mcu --no-display
```

切换 USB 摄像头编号：

```bash
python -m RaspberryPi.vision --config RaspberryPi/vision_config.example.json --camera-index 1 --debug
```

## 11. YOLO 怎么训练

不建议在树莓派上训练。推荐在 PC 或云 GPU 上训练，然后把模型复制到树莓派。

```mermaid
flowchart LR
    A["收集图片"] --> B["标注图片"]
    B --> C["生成 YOLO 数据集"]
    C --> D["PC / 云 GPU 训练"]
    D --> E["best.pt"]
    E --> F["导出轻量模型<br/>NCNN / ONNX"]
    F --> G["复制到树莓派"]
    G --> H["视觉服务加载模型"]
```

数据集结构：

```text
dataset/
├─ images/
│  ├─ train/
│  └─ val/
├─ labels/
│  ├─ train/
│  └─ val/
└─ cyber_pet.yaml
```

`cyber_pet.yaml` 示例：

```yaml
path: ./dataset
train: images/train
val: images/val

names:
  0: person
  1: hand
  2: umbrella
  3: bag
  4: obstacle
```

训练命令示例：

```bash
pip install ultralytics
yolo detect train data=cyber_pet.yaml model=yolo11n.pt epochs=100 imgsz=640
```

训练产物通常在：

```text
runs/detect/train/weights/best.pt
```

树莓派 5 推荐导出轻量格式，例如 NCNN：

```bash
yolo export model=best.pt format=ncnn
```

复制到项目：

```text
RaspberryPi/models/cyber_pet_ncnn_model/
```

## 12. YOLO 怎么导入项目

修改 `RaspberryPi/vision_config.example.json` 或复制一份自己的配置：

```json
{
  "detector": "yolo",
  "yolo": {
    "model_path": "RaspberryPi/models/cyber_pet_ncnn_model",
    "confidence_threshold": 0.35,
    "classes": ["person", "hand", "umbrella", "bag", "obstacle"]
  }
}
```

加载逻辑：

```mermaid
flowchart TD
    A["读取 vision_config.json"] --> B{"detector 是什么?"}
    B -->|"hog"| C["HOGPersonDetector"]
    B -->|"none"| D["NullDetector"]
    B -->|"yolo"| E["YoloDetector"]
    E --> F["加载 model_path"]
    F --> G["每帧调用 model.predict(frame)"]
    G --> H["转换成统一 Detection"]
```

如果模型路径不存在，程序会明确报错，提醒你先训练和导出模型。

## 13. 最小调通顺序

推荐按这个顺序走：

1. `detector=none`：确认服务能启动。
2. `detector=hog`：确认摄像头能打开并输出人形检测。
3. `--live-mcu`：确认树莓派能发串口命令给 MCU。
4. 训练 YOLO，得到 `best.pt`。
5. 导出 NCNN，把模型复制到 `RaspberryPi/models/`。
6. 改成 `detector=yolo`。
7. 用 `--debug` 看识别框是否正确。
8. 最后上车低速测试。
