#!/usr/bin/env python3
"""Serial terminal: type text, Enter to send (with CRLF), Ctrl+C to exit.

Usage:
    python PC/serial_terminal.py --port COM5
    python PC/serial_terminal.py --port /dev/ttyUSB0 --baud 115200
"""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Serial terminal - type and send")
    p.add_argument("--port", default="COM5", help="Serial port")
    p.add_argument("--baud", type=int, default=115200, help="Baud rate")
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        import serial
    except ImportError:
        print("pyserial not installed: pip install pyserial")
        sys.exit(1)

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.1)
    except Exception as e:
        print(f"Cannot open {args.port}: {e}")
        sys.exit(1)

    print(f"Connected: {args.port} @ {args.baud}")
    print("Type text and press Enter to send. Ctrl+C to exit.")
    print()

    try:
        while True:
            line = input("> ")
            if not line:
                continue
            # Auto-add CRLF (0x0D 0x0A)
            ser.write((line + "\r\n").encode("ascii"))
            ser.flush()
            print(f"  TX: {line}")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        ser.close()
        print("Port closed.")


if __name__ == "__main__":
    main()