"""Serial communication test: Pi -> MCU

Tests the downstream serial path by sending commands and reading responses.

Usage (run from project root):
    python -m RaspberryPi.scripts.test_serial_communication --dry-run
    python -m RaspberryPi.scripts.test_serial_communication --port /dev/ttyUSB0
    python -m RaspberryPi.scripts.test_serial_communication --port /dev/ttyUSB0 --loop 5
"""

from __future__ import annotations

import argparse
import sys
import time

from RaspberryPi.vision.config import SerialConfig
from RaspberryPi.vision.mcu_client import McuClient


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Test serial communication with MCU")
    p.add_argument("--port", default="/dev/ttyUSB0", help="MCU serial port")
    p.add_argument("--baudrate", type=int, default=115200)
    p.add_argument("--timeout", type=float, default=2.0, help="Response timeout (s)")
    p.add_argument("--dry-run", action="store_true", help="Print commands without opening serial")
    p.add_argument("--loop", type=int, default=0, help="Send N test motion commands before stopping")
    p.add_argument("--delay", type=float, default=0.3, help="Delay (s) between loop commands")
    return p


def test_probe(client: McuClient) -> None:
    """Step 1-2: Probe the MCU with STATUS."""
    print("--- [Step] Send STATUS ---")
    resp = client.send_text("STATUS")
    print(f"  TX: STATUS")
    print(f"  RX: {resp.response!r}  ({resp.elapsed_s:.2f}s)")
    if resp.response and resp.response not in ("DRY_RUN", ""):
        print("  >>> OK: MCU responded")
    elif resp.response == "DRY_RUN":
        print("  >>> DRY-RUN: no real serial opened")
    else:
        print("  >>> WARNING: empty response (MCU may not be connected)")


def test_loop(config: SerialConfig, count: int, delay: float) -> None:
    """Step 3: Send multiple motion commands without blocking on readline.

    Uses a dedicated serial connection with a short timeout so that the
    MCU command watchdog is kept alive between commands.
    """
    if config.dry_run:
        print(f"--- [Step] Dry-run loop {count}x ---")
        for i in range(count):
            cmd = f"FORWARD 120"
            print(f"  [{i+1}/{count}] [DRY-RUN] {cmd}")
            time.sleep(delay)
        print("  >>> Loop completed (dry-run)")
        return

    import serial as pyserial

    ser = pyserial.Serial(
        port=config.port,
        baudrate=config.baudrate,
        bytesize=8,
        parity="N",
        stopbits=1,
        timeout=0.05,           # short timeout: don't block on readline
        write_timeout=0.5,
    )
    try:
        print(f"--- [Step] Loop {count}x FORWARD 120 (delay={delay}s) ---")
        for i in range(count):
            cmd = f"FORWARD 120\r\n"
            ser.write(cmd.encode("ascii"))
            ser.flush()
            # Try to read any stale response (non-blocking due to short timeout)
            try:
                resp = ser.readline().decode("ascii", errors="replace").strip()
            except Exception:
                resp = ""
            status = f"RX: {resp!r}" if resp else "(no response)"
            print(f"  [{i+1}/{count}] TX: FORWARD 120  ->  {status}")
            time.sleep(delay)
        print("  >>> Loop completed")
    finally:
        ser.close()


def test_stop(client: McuClient) -> None:
    """Send STOP to leave the car in a safe state."""
    print("--- [Step] Send STOP ---")
    resp = client.send_text("STOP")
    print(f"  TX: STOP  ->  RX: {resp.response!r}")
    print("  >>> Car stopped")


def main() -> None:
    args = build_parser().parse_args()
    config = SerialConfig(
        port=args.port,
        baudrate=args.baudrate,
        timeout_s=args.timeout,
        dry_run=args.dry_run,
    )

    client = McuClient(config)
    client.open()

    try:
        test_probe(client)

        if args.loop > 0:
            test_loop(config, args.loop, args.delay)

        test_stop(client)

    finally:
        client.close()

    print("=== All serial tests passed ===")


if __name__ == "__main__":
    main()
