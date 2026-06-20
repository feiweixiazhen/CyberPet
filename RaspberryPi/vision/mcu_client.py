from __future__ import annotations

import time
from dataclasses import dataclass

from .config import SerialConfig
from .events import MotionCommand


@dataclass
class McuResponse:
    command: str
    response: str
    elapsed_s: float


class McuClient:
    def __init__(self, config: SerialConfig) -> None:
        self.config = config
        self._serial = None
        self.last_command: str | None = None

    def open(self) -> None:
        if self.config.dry_run:
            return

        import serial

        self._serial = serial.Serial(
            port=self.config.port,
            baudrate=self.config.baudrate,
            bytesize=8,
            parity="N",
            stopbits=1,
            timeout=self.config.timeout_s,
            write_timeout=self.config.timeout_s,
        )

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    def send_text(self, command: str) -> McuResponse:
        clean = command.strip().upper()
        started = time.monotonic()
        self.last_command = clean

        if self.config.dry_run:
            print(f"[MCU DRY-RUN] {clean}")
            return McuResponse(clean, "DRY_RUN", time.monotonic() - started)

        if self._serial is None:
            raise RuntimeError("MCU serial port is not open")

        self._serial.write((clean + "\r\n").encode("ascii"))
        self._serial.flush()
        response = self._serial.readline().decode("ascii", errors="replace").strip()
        return McuResponse(clean, response, time.monotonic() - started)

    def send_motion(self, command: MotionCommand) -> McuResponse:
        return self.send_text(command.to_mcu_text())

    def handshake(self) -> None:
        self.send_text("STOP")
        self.send_text("STATUS")
