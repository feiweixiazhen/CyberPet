from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping


ACTION_COMMANDS = {
    "forward": "FORWARD",
    "backward": "BACKWARD",
    "left": "LEFT",
    "right": "RIGHT",
    "rotate_left": "ROTATE_L",
    "rotate_right": "ROTATE_R",
}

DEFAULT_KEY_BINDINGS = {
    "forward": "up",
    "backward": "down",
    "left": "left",
    "right": "right",
    "rotate_left": "q",
    "rotate_right": "e",
}


class SerialOpenError(RuntimeError):
    def __init__(self, port: str, original: Exception, attempts: int = 1) -> None:
        super().__init__(format_serial_open_error(port, original, attempts))
        self.port = port
        self.original = original
        self.attempts = attempts


@dataclass(frozen=True)
class SerialSettings:
    port: str = "COM5"
    baudrate: int = 115200
    timeout_s: float = 0.2
    dry_run: bool = False
    open_retries: int = 3
    open_retry_delay_s: float = 1.5
    post_close_delay_s: float = 1.0


@dataclass(frozen=True)
class KeyboardControlConfig:
    serial: SerialSettings = SerialSettings()
    speed: int = 120
    send_interval_s: float = 0.05
    exit_key: str = "esc"
    keys: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_KEY_BINDINGS))

    def validate(self) -> None:
        if not 1 <= self.speed <= 500:
            raise ValueError("speed must be between 1 and 500")
        if self.send_interval_s <= 0:
            raise ValueError("send_interval_s must be greater than 0")
        if self.serial.open_retries < 1:
            raise ValueError("serial.open_retries must be at least 1")
        if self.serial.open_retry_delay_s < 0:
            raise ValueError("serial.open_retry_delay_s must be greater than or equal to 0")
        if self.serial.post_close_delay_s < 0:
            raise ValueError("serial.post_close_delay_s must be greater than or equal to 0")

        unknown_actions = set(self.keys) - set(ACTION_COMMANDS)
        if unknown_actions:
            names = ", ".join(sorted(unknown_actions))
            raise ValueError(f"unknown key action(s): {names}")

        normalized_keys = [normalize_key_name(key) for key in self.keys.values()]
        if len(normalized_keys) != len(set(normalized_keys)):
            raise ValueError("each action must use a unique key")

    @property
    def key_to_action(self) -> dict[str, str]:
        return {normalize_key_name(key): action for action, key in self.keys.items()}


def _section(data: Mapping[str, object], name: str) -> dict[str, object]:
    value = data.get(name, {})
    return dict(value) if isinstance(value, dict) else {}


def load_config(path: str | Path | None) -> KeyboardControlConfig:
    if path is None:
        config = KeyboardControlConfig()
        config.validate()
        return config

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    serial_raw = _section(raw, "serial")
    keys_raw = _section(raw, "keys")

    keys = dict(DEFAULT_KEY_BINDINGS)
    keys.update({str(action): str(key) for action, key in keys_raw.items()})

    config = KeyboardControlConfig(
        serial=SerialSettings(**serial_raw),
        speed=int(raw.get("speed", 120)),
        send_interval_s=float(raw.get("send_interval_s", 0.05)),
        exit_key=str(raw.get("exit_key", "esc")),
        keys=keys,
    )
    config.validate()
    return config


def normalize_key_name(key_name: str) -> str:
    name = key_name.strip().lower()
    if name.startswith("key."):
        name = name[4:]
    return name


def pynput_key_to_name(key: object) -> str:
    char = getattr(key, "char", None)
    if char:
        return normalize_key_name(str(char))

    name = getattr(key, "name", None)
    if name:
        return normalize_key_name(str(name))

    text = str(key)
    if text.startswith("Key."):
        text = text[4:]
    return normalize_key_name(text.strip("'"))


class SerialCommandSender:
    def __init__(
        self,
        settings: SerialSettings,
        serial_factory: Callable[..., object] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._serial = None
        self._serial_factory = serial_factory
        self._sleep = sleep

    def open(self) -> None:
        if self.settings.dry_run:
            print("[DRY-RUN] Serial output only; no Bluetooth COM port opened.")
            return

        if self._serial_factory is None:
            import serial

            serial_factory = serial.Serial
        else:
            serial_factory = self._serial_factory

        attempts = max(1, self.settings.open_retries)
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                self._serial = serial_factory(
                    port=self.settings.port,
                    baudrate=self.settings.baudrate,
                    bytesize=8,
                    parity="N",
                    stopbits=1,
                    timeout=self.settings.timeout_s,
                    write_timeout=self.settings.timeout_s,
                )
                return
            except Exception as exc:
                last_exc = exc
                if attempt < attempts:
                    print(
                        f"打开 {self.settings.port} 失败，第 {attempt}/{attempts} 次；"
                        f"{self.settings.open_retry_delay_s:.1f} 秒后重试：{exc}",
                        file=sys.stderr,
                    )
                    self._sleep(self.settings.open_retry_delay_s)

        assert last_exc is not None
        raise SerialOpenError(self.settings.port, last_exc, attempts) from last_exc

    def close(self) -> None:
        closed = False
        if self._serial is not None:
            self._serial.close()
            self._serial = None
            closed = True
        if closed and self.settings.post_close_delay_s > 0:
            self._sleep(self.settings.post_close_delay_s)

    def send(self, command: str) -> None:
        clean = command.strip().upper()
        if self.settings.dry_run:
            print(f"[DRY-RUN TX] {clean}")
            return
        if self._serial is None:
            raise RuntimeError("serial port is not open")
        self._serial.write((clean + "\r\n").encode("ascii"))
        self._serial.flush()

    def readline(self, timeout_s: float | None = None) -> str:
        if self.settings.dry_run:
            return "DRY_RUN"
        if self._serial is None:
            raise RuntimeError("serial port is not open")
        if timeout_s is None:
            return self._serial.readline().decode("ascii", errors="replace").strip()

        original_timeout = self._serial.timeout
        self._serial.timeout = timeout_s
        try:
            return self._serial.readline().decode("ascii", errors="replace").strip()
        finally:
            self._serial.timeout = original_timeout


class KeyboardCarController:
    def __init__(
        self,
        config: KeyboardControlConfig,
        send_command: Callable[[str], None],
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        config.validate()
        self.config = config
        self._send_command = send_command
        self._now = now
        self._lock = threading.Lock()
        self._pressed_order: list[str] = []
        self._last_sent_action: str | None = None
        self._next_send_at = 0.0
        self._stop_sent = False

    def press_key(self, key_name: str) -> bool:
        key = normalize_key_name(key_name)
        if key not in self.config.key_to_action:
            return False

        with self._lock:
            previous_action = self._active_action_locked()
            if key not in self._pressed_order:
                self._pressed_order.append(key)
            if self._active_action_locked() != previous_action:
                self._next_send_at = self._now()
        return True

    def release_key(self, key_name: str) -> bool:
        key = normalize_key_name(key_name)
        if key not in self.config.key_to_action:
            return False

        with self._lock:
            previous_action = self._active_action_locked()
            self._pressed_order = [pressed for pressed in self._pressed_order if pressed != key]
            if self._active_action_locked() != previous_action:
                self._next_send_at = self._now()
        return True

    def tick(self) -> None:
        now = self._now()
        with self._lock:
            action = self._active_action_locked()
            if action is None:
                if not self._stop_sent:
                    self._send_command("STOP")
                    self._stop_sent = True
                    self._last_sent_action = None
                return

            if action != self._last_sent_action or now >= self._next_send_at:
                command = f"{ACTION_COMMANDS[action]} {self.config.speed}"
                self._send_command(command)
                self._last_sent_action = action
                self._stop_sent = False
                self._next_send_at = now + self.config.send_interval_s

    def stop_all(self) -> None:
        with self._lock:
            self._pressed_order.clear()
            self._send_command("STOP")
            self._stop_sent = True
            self._last_sent_action = None
            self._next_send_at = self._now() + self.config.send_interval_s

    def _active_action_locked(self) -> str | None:
        if not self._pressed_order:
            return None
        return self.config.key_to_action[self._pressed_order[-1]]


def _apply_overrides(
    config: KeyboardControlConfig,
    port: str | None,
    speed: int | None,
    dry_run: bool,
    open_retries: int | None = None,
    open_retry_delay_s: float | None = None,
    post_close_delay_s: float | None = None,
) -> KeyboardControlConfig:
    serial_settings = config.serial
    if port is not None:
        serial_settings = replace(serial_settings, port=port)
    if dry_run:
        serial_settings = replace(serial_settings, dry_run=True)
    if open_retries is not None:
        serial_settings = replace(serial_settings, open_retries=open_retries)
    if open_retry_delay_s is not None:
        serial_settings = replace(serial_settings, open_retry_delay_s=open_retry_delay_s)
    if post_close_delay_s is not None:
        serial_settings = replace(serial_settings, post_close_delay_s=post_close_delay_s)
    if speed is not None:
        config = replace(config, speed=speed)
    config = replace(config, serial=serial_settings)
    config.validate()
    return config


def _print_startup_help(config: KeyboardControlConfig) -> None:
    print("CyberPet PC keyboard controller")
    print(f"Serial: {config.serial.port} @ {config.serial.baudrate}")
    print(f"Speed: {config.speed}, interval: {config.send_interval_s:.3f}s")
    print("Controls:")
    for action, key in config.keys.items():
        print(f"  {key}: {ACTION_COMMANDS[action]} {config.speed}")
    print(f"  {config.exit_key}: exit")


def format_serial_open_error(port: str, exc: Exception, attempts: int = 1) -> str:
    raw = str(exc)
    lines = [
        f"无法打开蓝牙串口 {port}: {raw}",
        "",
        "请按下面顺序检查：",
        "1. 在 Windows 蓝牙设置中确认 ESP32_Car 已配对。",
        "2. 打开“更多蓝牙设置 -> COM 端口”，确认使用的是 ESP32_Car 的“传出”端口。",
        "3. 如果刚重新配对过，端口号可能已经变化，请运行 --list-ports 查看。",
        "4. 关闭串口助手、Arduino 串口监视器、手机蓝牙连接等占用同一 ESP32 的程序。",
        "5. 重启 ESP32 后再连接；ESP32 程序应运行 BT2Usart_esp32.ino，蓝牙名为 ESP32_Car。",
    ]
    if attempts > 1:
        lines.insert(1, f"已自动重试 {attempts} 次，仍未成功。")
    if "121" in raw or "信号灯超时时间已到" in raw:
        lines.insert(
            2,
            "Windows 错误 121 表示系统向该蓝牙 SPP 端口发起连接时超时，通常不是键盘控制逻辑问题。",
        )
    return "\n".join(lines)


def list_serial_ports() -> int:
    try:
        from serial.tools import list_ports
    except ModuleNotFoundError:
        print("未安装 pyserial，请先运行：pip install -r PC\\requirements.txt", file=sys.stderr)
        return 2

    ports = list(list_ports.comports())
    if not ports:
        print("没有发现串口。请先在 Windows 蓝牙中配对 ESP32_Car，并查看传出 COM 端口。")
        return 1

    for port in ports:
        print(f"{port.device}: {port.description}")
        if port.hwid:
            print(f"  {port.hwid}")
    return 0


def probe_serial(
    config: KeyboardControlConfig,
    command: str = "STATUS",
    timeout_s: float = 2.0,
    send_stop: bool = True,
) -> int:
    sender = SerialCommandSender(config.serial)
    opened = False
    try:
        sender.open()
        opened = True
        print(f"已打开 {config.serial.port} @ {config.serial.baudrate}")
        command = command.strip().upper()
        sender.send(command)
        print(f"TX: {command}")
        response = sender.readline(timeout_s=timeout_s)
        if response:
            print(f"RX: {response}")
            print("链路已通，可直接启动遥控模式。")
            return 0
        print(f"{timeout_s:.1f} 秒内未收到响应。")
        print("串口已打开，说明 PC 到 ESP32 蓝牙 SPP 基本可用。")
        print("请重点检查 ESP32 Serial2 与 STM32 的 TX/RX/GND 接线、STM32 是否上电，以及 STM32 固件是否正在运行。")
        return 1
    finally:
        if opened and send_stop:
            try:
                sender.send("STOP")
                print("TX: STOP")
            except Exception as exc:
                print(f"发送 STOP 失败：{exc}", file=sys.stderr)
        sender.close()


def run(config: KeyboardControlConfig) -> int:
    from pynput import keyboard

    sender = SerialCommandSender(config.serial)
    controller = KeyboardCarController(config, sender.send)
    should_stop = threading.Event()

    def on_press(key: object) -> bool | None:
        key_name = pynput_key_to_name(key)
        if key_name == normalize_key_name(config.exit_key):
            should_stop.set()
            return False
        controller.press_key(key_name)
        return None

    def on_release(key: object) -> bool | None:
        controller.release_key(pynput_key_to_name(key))
        return None

    def handle_signal(_signum: int, _frame: object) -> None:
        should_stop.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    sender.open()
    try:
        _print_startup_help(config)
        with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
            controller.tick()
            while listener.running and not should_stop.is_set():
                controller.tick()
                time.sleep(min(config.send_interval_s / 4, 0.01))
            listener.stop()
    finally:
        controller.stop_all()
        sender.close()
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Control the CyberPet car from a PC keyboard over an ESP32 Bluetooth COM port."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to keyboard_control_config.json. Defaults are used when omitted.",
    )
    parser.add_argument("--port", help="Override the Bluetooth outgoing COM port, for example COM5.")
    parser.add_argument("--speed", type=int, help="Override motion speed, 1-500.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without opening a COM port.")
    parser.add_argument("--open-retries", type=int, default=None, help="Serial open retry count. Default: 3.")
    parser.add_argument("--open-retry-delay", type=float, default=None, help="Seconds between serial open retries. Default: 1.5.")
    parser.add_argument("--post-close-delay", type=float, default=None, help="Seconds to wait after closing the serial port. Default: 1.0.")
    parser.add_argument("--list-ports", action="store_true", help="List serial ports visible to pyserial.")
    parser.add_argument("--probe", action="store_true", help="Open the serial port, send STATUS, print one response, then exit.")
    parser.add_argument("--probe-command", default="STATUS", help="Command to send with --probe. Default: STATUS.")
    parser.add_argument("--probe-timeout", type=float, default=2.0, help="Seconds to wait for one --probe response. Default: 2.0.")
    parser.add_argument("--no-probe-stop", action="store_true", help="Do not send STOP before exiting --probe.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.list_ports:
        return list_serial_ports()

    config = load_config(args.config)
    config = _apply_overrides(
        config,
        args.port,
        args.speed,
        args.dry_run,
        open_retries=args.open_retries,
        open_retry_delay_s=args.open_retry_delay,
        post_close_delay_s=args.post_close_delay,
    )
    try:
        if args.probe:
            return probe_serial(
                config,
                command=args.probe_command,
                timeout_s=args.probe_timeout,
                send_stop=not args.no_probe_stop,
            )
        return run(config)
    except SerialOpenError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
