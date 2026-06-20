# Cyber Pet Raspberry Pi Vision MVP

树莓派视觉服务负责打开摄像头、读取图像、调用检测模型、输出视觉事件，并把稳定的人体跟踪结果转换成 MCU 串口命令。

详细架构、框图、YOLO 训练和导入流程见 [docs/vision_architecture.md](docs/vision_architecture.md)。

## 1. 安装依赖

PC 或 USB 摄像头开发：

```bash
cd D:/CyberPet/Detect
python -m venv .venv
.venv/Scripts/activate
pip install -r RaspberryPi/requirements.txt
```

树莓派（环境信息见第 6 节）：

```bash
cd ~/cyberpet
source yolo_env_2/bin/activate
pip install -r RaspberryPi/requirements.txt
```

## 2. 启动视觉服务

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
python -m RaspberryPi.vision --config RaspberryPi/vision_config.example.json --serial-port /dev/ttyUSB0 --live-mcu --no-display
```

## 3. 切换摄像头

临时切换 USB 摄像头编号：

```bash
python -m RaspberryPi.vision --config RaspberryPi/vision_config.example.json --camera-index 1 --debug
```

配置文件中也可以改：

```json
{
  "camera": {
    "backend": "opencv",
    "index": 1
  }
}
```

CSI 摄像头使用：

```json
{
  "camera": {
    "backend": "picamera2",
    "width": 640,
    "height": 480
  }
}
```

## 4. 接入 YOLO 模型

默认配置是 `detector: "hog"`，可以不用模型先跑通摄像头。接入 YOLO 后改成：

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

由于环境已安装 `ultralytics` + `torch`，`model_path` 支持以下两种格式：

| 格式 | 说明 | 典型路径 |
|------|------|----------|
| NCNN 目录 | 树莓派上推理效率更高 | `RaspberryPi/models/cyber_pet_ncnn_model` |
| PyTorch .pt | PC 训练后直接导出使用 | `RaspberryPi/models/cyber_pet_torch_model.pt` |

模型建议在 PC 或云 GPU 训练，再导出 NCNN 或 .pt 放到 `RaspberryPi/models/`。树莓派主要负责推理，不建议训练。

## 5. 输出事件示例

视觉服务会输出 JSON Lines：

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
    }
  ]
}
```

## Safety defaults

- 默认 `dry_run=true`，只打印 MCU 命令，不写串口。
- 只有加 `--live-mcu` 才会控制真实 MCU。
- 自动速度限制在 `80-180`。
- 目标丢失、目标过近、服务退出时都会发送 `STOP`。
- STM32 固件也有通信看门狗，运动命令断流会自动停车。

## 6. 树莓派环境参考

以下信息记录在 `AGENTS.md` 中，供开发和部署参考：

- **系统 Python 版本**: 3.13.15
- **项目目录**: `~/cyberpet`
- **虚拟环境名称**: `yolo_env_2`
- **虚拟环境路径**: `~/cyberpet/yolo_env_2`
- **已安装关键库**: numpy, opencv-python, torch, torchvision, torchaudio, ultralytics, picamera2

激活虚拟环境：

```bash
source ~/cyberpet/yolo_env_2/bin/activate
```
