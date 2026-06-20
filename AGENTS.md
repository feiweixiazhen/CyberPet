# CyberPet Detect --- 项目架构说明

本项目是一个麦克纳姆轮小车控制系统，包含三个子系统，按数据流方向依次为：上位机（PC 键盘 / 树莓派视觉）-> 串口命令 -> MCU（STM32）-> 电机驱动。

---

## 1. MCU --- 接收上游指令，驱动电机

- **路径**: MCU/
- **硬件**: STM32F4，Keil MDK 工程（Moter_Driver_Test.uvprojx）
- **核心文件**:
  - main.c --- 初始化外设（USART1、电机、编码器、OLED、定时器），主循环调用 CarCtrl_ProcessCommand() 处理串口指令
  - Device/CarCtrl.c --- 麦克纳姆轮运动学解算，接收文本命令驱动 4 路电机
  - Hardware/motor.c --- 电机 GPIO/PWM 底层驱动
  - Hardware/Encoder.c --- 正交编码器读取（PD1/PD4 外部中断）
  - User/usart.c --- USART1 中断接收，CRLF 结尾的一行作为完整命令帧
- **串口参数**: 115200 8N1，PA9(TX) PA10(RX)
- **通信协议**: 每条命令以 CRLF 结束，文本格式（不区分大小写），支持命令：
  - FORWARD <speed> --- 全向前进
  - BACKWARD <speed> --- 全向后退
  - LEFT <speed> --- 左平移
  - RIGHT <speed> --- 右平移
  - ROTATE_L <speed> --- 原地左旋
  - ROTATE_R <speed> --- 原地右旋
  - TURN_LEFT <speed> <ratio> --- 差速左转（前进中偏左）
  - TURN_RIGHT <speed> <ratio> --- 差速右转（前进中偏右）
  - STOP --- 急停
  - STATUS --- 查询状态，返回当前测速编码器读数
- **安全机制**: 命令看门狗。小车运动期间每次收到有效运动指令重置计数器；上游静默超时后自动停车，避免失控

---

## 2. PC --- 键盘控制，发送指令到下游 MCU

- **路径**: PC/
- **核心文件**: keyboard_car_control.py
- **通信方式**: 通过蓝牙 SPP 或 USB 转串口连接至 MCU（默认 COM5 @ 115200），也可经 ESP32 蓝牙透传
- **按键映射**: 支持可配置映射，默认值在 DEFAULT_KEY_BINDINGS 中定义：
  - Up -> FORWARD
  - Down -> BACKWARD
  - Left -> LEFT
  - Right -> RIGHT
  - Q -> ROTATE_L
  - E -> ROTATE_R
  - Esc -> 退出
- **配置**: 支持 JSON 配置文件（示例见 keyboard_control_config.example.json），可自定义串口参数、按键、速度等
- **启动**: python keyboard_car_control.py [--config <path>] [--port COM5] [--speed 120]
- **辅助功能**:
  - --probe --- 发送测试命令并读取一行响应，验证 MCU 连通性
  - --list-ports --- 列出系统可用串口
  - --dry-run --- 仅打印命令，不打开串口（调试用）

---

## 3. 树莓派 --- 视觉检测前方障碍物/目标，发送指令到下游 MCU

- **路径**: RaspberryPi/vision/
- **核心文件**:
  - service.py / __main__.py --- 主入口，编排摄像头 -> 检测 -> 规划 -> 发送循环
  - camera.py --- 摄像头抽象层（OpenCV USB / Picamera2 CSI）
  - detector.py --- 检测后端（HOG 人检测 / YOLO NCNN 模型），支持可配置类别
  - motion_planner.py --- 运动规划器，根据目标中心位置偏移生成 FORWARD / TURN_LEFT / TURN_RIGHT / STOP，含平滑滤波、候选帧确认、目标丢失超时、过近距离保护
  - mcu_client.py --- 串口客户端，将 MotionCommand 序列化为文本并发送到 MCU（默认 /dev/ttyAMA0 @ 115200）
  - publisher.py --- JSON Lines 事件发布（vision/detections）
  - config.py --- 配置模型定义（CameraConfig、SerialConfig、PlannerConfig、YoloConfig 等）
- **通信协议**: 同 MCU 串口协议，MotionCommand 内部通过 to_mcu_text() 序列化
- **配置**: vision_config.example.json，通过 --config 或命令行参数覆盖
- **安全机制**:
  - 默认 dry_run=True，仅打印命令不操作串口
  - --live-mcu 标志开启真实控制
  - 速度钳制在 min_speed ~ max_speed（默认 80~180）
  - 目标丢失超时、目标过近、服务退出时均发送 STOP
  **树莓派环境**:
  - 系统python版本 3.13.15
  - 项目文件夹~/cyberpet
  - 虚拟环境名称 yolo_env_2
  - 虚拟环境文件夹~/cyberpet/yolo_env_2
  - 已经安装的关键库 numpy opencv-python torch torchvision torchaudio ultralytics picamera2 
- **启动示例**:
  - Dry-run 调试: python -m RaspberryPi.vision --config vision_config.example.json --debug
  - 无屏幕运行: python -m RaspberryPi.vision --config vision_config.example.json --no-display
  - 真实 MCU: python -m RaspberryPi.vision --config vision_config.example.json --serial-port /dev/ttyAMA0 --live-mcu --no-display

---

## 测试

- **路径**: tests/
- test_motion_planner.py --- 运动规划器单元测试
- test_keyboard_car_control.py --- 键盘控制单元测试
- test_detector_config.py --- 检测器配置测试
- 运行: python -m unittest discover tests/
