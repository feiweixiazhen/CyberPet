import io
import unittest
from contextlib import redirect_stdout
from contextlib import redirect_stderr
from pathlib import Path

from PC.keyboard_car_control import (
    KeyboardCarController,
    KeyboardControlConfig,
    SerialCommandSender,
    SerialOpenError,
    SerialSettings,
    format_serial_open_error,
    load_config,
    parse_args,
    probe_serial,
)


class FakeClock:
    def __init__(self, start=0.0):
        self.value = start

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class FakeSerialPort:
    def __init__(self, response=b"status:STOP | speed:0\r\n"):
        self.timeout = 0.2
        self.writes = []
        self.response = response
        self.closed = False

    def write(self, data):
        self.writes.append(data)

    def flush(self):
        pass

    def readline(self):
        return self.response

    def close(self):
        self.closed = True


class KeyboardCarControllerTest(unittest.TestCase):
    def make_controller(self, speed=120, interval=0.05):
        clock = FakeClock()
        sent = []
        config = KeyboardControlConfig(speed=speed, send_interval_s=interval)
        controller = KeyboardCarController(config, sent.append, now=clock)
        return controller, clock, sent

    def test_press_forward_sends_periodic_command(self):
        controller, clock, sent = self.make_controller()

        controller.press_key("up")
        controller.tick()
        self.assertEqual(sent, ["FORWARD 120"])

        clock.advance(0.04)
        controller.tick()
        self.assertEqual(sent, ["FORWARD 120"])

        clock.advance(0.01)
        controller.tick()
        self.assertEqual(sent, ["FORWARD 120", "FORWARD 120"])

    def test_release_sends_stop_once(self):
        controller, _clock, sent = self.make_controller()

        controller.press_key("down")
        controller.tick()
        controller.release_key("down")
        controller.tick()
        controller.tick()

        self.assertEqual(sent, ["BACKWARD 120", "STOP"])

    def test_last_pressed_key_wins_and_release_falls_back(self):
        controller, _clock, sent = self.make_controller()

        controller.press_key("left")
        controller.tick()
        controller.press_key("q")
        controller.tick()
        controller.release_key("q")
        controller.tick()

        self.assertEqual(sent, ["LEFT 120", "ROTATE_L 120", "LEFT 120"])

    def test_default_config_loads_without_file(self):
        config = load_config(None)

        self.assertEqual(config.serial.port, "COM5")
        self.assertEqual(config.speed, 120)
        self.assertEqual(config.keys["forward"], "up")

    def test_example_config_loads(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "PC" / "keyboard_control_config.example.json")

        self.assertEqual(config.serial.baudrate, 115200)
        self.assertEqual(config.serial.open_retries, 3)
        self.assertEqual(config.send_interval_s, 0.05)
        self.assertEqual(config.keys["rotate_right"], "e")

    def test_serial_timeout_error_includes_bluetooth_hints(self):
        message = format_serial_open_error(
            "COM5", OSError(22, "信号灯超时时间已到", None, 121), attempts=3
        )

        self.assertIn("Windows 错误 121", message)
        self.assertIn("已自动重试 3 次", message)
        self.assertIn("传出", message)
        self.assertIn("--list-ports", message)

    def test_diagnostic_args_parse(self):
        args = parse_args(["--list-ports"])
        self.assertTrue(args.list_ports)

        args = parse_args(
            [
                "--probe",
                "--port",
                "COM7",
                "--probe-command",
                "HELP",
                "--probe-timeout",
                "3",
                "--open-retries",
                "4",
                "--open-retry-delay",
                "0.5",
                "--post-close-delay",
                "0.25",
                "--no-probe-stop",
            ]
        )
        self.assertTrue(args.probe)
        self.assertEqual(args.port, "COM7")
        self.assertEqual(args.probe_command, "HELP")
        self.assertEqual(args.probe_timeout, 3)
        self.assertEqual(args.open_retries, 4)
        self.assertEqual(args.open_retry_delay, 0.5)
        self.assertEqual(args.post_close_delay, 0.25)
        self.assertTrue(args.no_probe_stop)

    def test_serial_open_retries_until_success(self):
        calls = []

        def factory(**_kwargs):
            calls.append("open")
            if len(calls) < 3:
                raise OSError(22, "信号灯超时时间已到", None, 121)
            return FakeSerialPort()

        settings = SerialSettings(open_retries=3, open_retry_delay_s=0, post_close_delay_s=0)
        sender = SerialCommandSender(settings, serial_factory=factory, sleep=lambda _seconds: None)

        with redirect_stderr(io.StringIO()):
            sender.open()

        self.assertEqual(len(calls), 3)

    def test_serial_open_retry_exhaustion_raises_helpful_error(self):
        def factory(**_kwargs):
            raise OSError(22, "信号灯超时时间已到", None, 121)

        settings = SerialSettings(open_retries=2, open_retry_delay_s=0, post_close_delay_s=0)
        sender = SerialCommandSender(settings, serial_factory=factory, sleep=lambda _seconds: None)

        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SerialOpenError) as raised:
                sender.open()

        self.assertEqual(raised.exception.attempts, 2)
        self.assertIn("Windows 错误 121", str(raised.exception))

    def test_probe_dry_run_sends_stop_by_default(self):
        config = KeyboardControlConfig(serial=SerialSettings(dry_run=True, post_close_delay_s=0))
        output = io.StringIO()

        with redirect_stdout(output):
            result = probe_serial(config, timeout_s=0)

        self.assertEqual(result, 0)
        self.assertIn("[DRY-RUN TX] STATUS", output.getvalue())
        self.assertIn("[DRY-RUN TX] STOP", output.getvalue())

    def test_probe_can_skip_stop(self):
        config = KeyboardControlConfig(serial=SerialSettings(dry_run=True, post_close_delay_s=0))
        output = io.StringIO()

        with redirect_stdout(output):
            result = probe_serial(config, timeout_s=0, send_stop=False)

        self.assertEqual(result, 0)
        self.assertIn("[DRY-RUN TX] STATUS", output.getvalue())
        self.assertNotIn("[DRY-RUN TX] STOP", output.getvalue())


if __name__ == "__main__":
    unittest.main()
