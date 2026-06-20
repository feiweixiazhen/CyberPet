
#!/usr/bin/env python3
"""Serial diagnostics: find which port connects to the STM32.

Runs checks:
  1. List all serial devices and symlinks
  2. Detect console/shell interference on serial
  3. Test each candidate port: send STATUS, inspect response
  4. Report the correct device name and fix steps

Usage:
    python -m RaspberryPi.scripts.diagnose_serial
    python -m RaspberryPi.scripts.diagnose_serial --port /dev/ttyS0
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Diagnose serial port to STM32")
    p.add_argument("--port", default=None, help="Specific port to test")
    p.add_argument("--baudrate", type=int, default=115200)
    p.add_argument("--timeout", type=float, default=1.5)
    return p


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def ok(msg: str) -> None:
    print(f"  [OK] {msg}")


def warn(msg: str) -> None:
    print(f"  [!] {msg}")


def fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode("utf-8", errors="replace")
    except Exception:
        return ""


def list_serial_devices() -> list[str]:
    section("1. Serial devices")
    found = sorted(
        str(d) for d in Path("/dev").iterdir()
        if d.name.startswith(("ttyAMA", "ttyS", "ttyUSB", "ttyACM"))
    )
    if not found:
        fail("No serial devices found!")
        return []
    for d in found:
        info = sh(["udevadm", "info", "--query=property", d])
        model = ""
        for line in info.splitlines():
            if "ID_MODEL" in line and "ID_MODEL_FROM" not in line:
                model = line.split("=", 1)[-1]
                break
        tag = f"  ({model})" if model else ""
        print(f"    {d}{tag}")

    section("2. Symlinks")
    for link, desc in [("/dev/ttyUSB0", "GPIO UART"), ("/dev/serial1", "Bluetooth UART")]:
        if os.path.exists(link):
            print(f"    {link} -> {os.readlink(link)}  ({desc})")
        else:
            warn(f"    {link} -- missing")
    return found


def check_boot_config() -> None:
    section("3. Boot config")
    found_cmdline = False
    for p in ("/boot/cmdline.txt", "/boot/firmware/cmdline.txt"):
        if os.path.exists(p):
            found_cmdline = True
            filetext = Path(p).read_text().strip()
            if "console=" in filetext:
                for w in filetext.split():
                    if w.startswith("console="):
                        warn("Console attached: " + w + " (in " + p + ")")
                        print("    This causes interference on the UART.")
                        print("    Fix: edit the file, remove the console entry, reboot.")
            else:
                ok("No console= on serial port")
            break
    if not found_cmdline:
        fail("Cannot find cmdline.txt")

    for p in ("/boot/config.txt", "/boot/firmware/config.txt"):
        if os.path.exists(p):
            content = Path(p).read_text()
            if "dtoverlay=disable-bt" in content:
                ok("dtoverlay=disable-bt found (Bluetooth freed)")
            else:
                warn("dtoverlay=disable-bt NOT found")
                print("    Add 'dtoverlay=disable-bt' to free ttyAMA0 from Bluetooth.")
            if "enable_uart=1" in content:
                ok("enable_uart=1 found")
            else:
                warn("enable_uart=1 NOT found (mini UART may be unreliable)")
            break


def test_port(port: str, baud: int, timeout: float) -> bool:
    print(f"\n  --- Testing {port} @ {baud} ---")
    try:
        import serial
    except ImportError:
        fail("pyserial not installed"); return False

    try:
        ser = serial.Serial(port=port, baudrate=baud, timeout=timeout, write_timeout=0.5)
    except serial.SerialException as e:
        fail(f"Cannot open: {e}")
        return False

    try:
        ser.write(b"STATUS\r\n")
        ser.flush()
        deadline = time.monotonic() + timeout
        lines = []
        while time.monotonic() < deadline:
            try:
                line = ser.readline().decode("ascii", errors="replace").strip()
                if line:
                    lines.append(line)
            except Exception:
                break

        if not lines:
            warn("No response (STM32 not connected or wrong port)")
            return False

        ok(f"Got {len(lines)} response(s)")
        for line in lines:
            low = line.lower()
            clean = repr(line)
            if any(kw in low for kw in ("login", "password", "raspberrypi")):
                fail(f"CONSOLE/LOGIN detected -> {clean}")
                print("    The Linux console is on this port. Remove console= from cmdline.txt.")
                return False
            elif any(kw in line.upper() for kw in ("STATUS", "ENCODER", "MOTOR", "SPEED", "STOP")):
                ok(f"MCU response -> {clean}")
                return True
            else:
                warn(f"Unknown -> {clean}")

        return False
    finally:
        ser.close()


def main() -> None:
    args = build_parser().parse_args()
    print(f"\n  Raspberry Pi -> STM32 Serial Diagnostics")
    print(f"  Baud: {args.baudrate}, Timeout: {args.timeout}s")

    devices = list_serial_devices()
    check_boot_config()

    section("4. Port test")
    test_ports = [args.port] if args.port else devices
    best = None
    for port in test_ports:
        if test_port(port, args.baudrate, args.timeout):
            if best is None:
                best = port

    section("5. Summary")
    gpio_port = "/dev/ttyUSB0" if os.path.exists("/dev/ttyUSB0") else None
    gpio_real = os.readlink(gpio_port) if gpio_port else None

    # Detect Bluetooth echo vs real MCU
    if best == "/dev/ttyUSB0" and gpio_real and gpio_real != "ttyAMA0":
        warn("The port that responded (/dev/ttyUSB0) is the BLUETOOTH UART")
        warn("Its \"STATUS\" response is a local echo, NOT the real MCU!")
        print()
        print("  The REAL GPIO UART (physical pins 8/10):")
        print("    " + gpio_port + " -> " + gpio_real)
        print("  But it got NO response - STM32 not connected or not powered.")
        best = None

    if best:
        ok(f"Working port: {best}")
        print(f"  Update your config or use --serial-port {best}")
    else:
        fail("No real MCU response found.")
        print()
        if gpio_port and gpio_real:
            print("  GPIO UART: " + gpio_port + " -> " + gpio_real)
            print("  No response from this port. Check the following:")
        else:
            print("  No GPIO UART (/dev/ttyUSB0) found on this system.")
        print()
        print("  1. Physical wiring:")
        print("     Pi TX (GPIO14, pin 8) -> STM32 RX (PA10)")
        print("     Pi RX (GPIO15, pin 10) -> STM32 TX (PA9)")
        print("     Pi GND (pin 6) -> STM32 GND")
        print()
        print("     Check: TX connects to RX, RX connects to TX (cross over)")
        print()
        print("  2. STM32 power:")
        print("     Is the STM32 board powered? (LED indicators?)")
        print("     Is the firmware running? (OLED display?)")
        print()
        print("  3. Quick manual test:")
        if gpio_port:
            print("     python -m RaspberryPi.scripts.test_serial_communication --port " + gpio_port)


if __name__ == "__main__":
    main()
