#!/usr/bin/env python3
"""Interactive serial sender: type text, Enter to send (with CRLF), Esc to exit.

Usage:
    python -m RaspberryPi.scripts.serial_send --port /dev/ttyUSB0
    python -m RaspberryPi.scripts.serial_send --port /dev/ttyUSB0 --baud 115200
"""

from __future__ import annotations

import argparse
import sys
import tty
import termios


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Serial sender - type, Enter to send, Esc to exit")
    p.add_argument("--port", default="/dev/ttyUSB0", help="Serial port")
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
    print("Type text, Enter to send. Esc to exit.")
    print()

    # Save terminal settings
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)

    try:
        # Set raw mode to capture individual key presses
        tty.setraw(fd)

        buf = ""
        while True:
            ch = sys.stdin.read(1)
            if ch == "\x1b":  # Esc
                print("\r\nExiting...")
                break
            elif ch == "\r":  # Enter
                line = buf
                buf = ""
                # Print newline in raw mode
                sys.stdout.write("\r\n")
                if not line:
                    continue
                ser.write((line + "\r\n").encode("ascii"))
                ser.flush()
                sys.stdout.write(f"  TX: {line}\r\n")
                sys.stdout.write("> ")
                sys.stdout.flush()
            elif ch == "\x7f":  # Backspace
                if len(buf) > 0:
                    buf = buf[:-1]
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
            elif ch.isprintable():
                buf += ch
                sys.stdout.write(ch)
                sys.stdout.flush()

    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        ser.close()
        print("Port closed.")


if __name__ == "__main__":
    main()