#!/usr/bin/env python3
from __future__ import annotations
import argparse, signal, sys, threading, time

ESC_MAP = {b"A": "FORWARD", b"B": "BACKWARD", b"C": "RIGHT", b"D": "LEFT"}
CHAR_MAP = {"i": "FORWARD", "I": "FORWARD", "k": "BACKWARD", "K": "BACKWARD",
            "j": "LEFT",    "J": "LEFT",    "l": "RIGHT",  "L": "RIGHT",
            "q": "ROTATE_L", "Q": "ROTATE_L", "e": "ROTATE_R", "E": "ROTATE_R"}

class CarCtrl:
    def __init__(self, send, speed):
        self._send = send; self._speed = speed
        self._current = None; self._last_send = 0.0
    def toggle(self, action):
        if self._current == action: self._current = None; self._send("STOP")
        else: self._current = action
    def stop(self): self._current = None; self._send("STOP")
    def tick(self):
        if self._current is None: return
        now = time.monotonic()
        if now - self._last_send >= 0.05:
            self._send(f"{self._current} {self._speed}")
            self._last_send = now

def read_esc_seq():
    import select
    nxt = b""; d = b""
    r, _, _ = select.select([sys.stdin], [], [], 0.02)
    if r: nxt = sys.stdin.buffer.read(1)
    if nxt == b"[":
        r2, _, _ = select.select([sys.stdin], [], [], 0.02)
        if r2: d = sys.stdin.buffer.read(1)
    return d

def key_reader(ctrl, stop, debug):
    import select, tty, termios
    fd = sys.stdin.fileno(); old = termios.tcgetattr(fd); tty.setcbreak(fd)
    try:
        while not stop.is_set():
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if not r: continue
            ch = sys.stdin.buffer.read(1)
            if not ch: continue
            if ch == b"\x03":
                if debug: print("[KEY] Ctrl+C"); stop.set(); break
            if ch == b" ":
                if debug: print("[KEY] Space"); ctrl.stop(); continue
            c = ch.decode("ascii", errors="ignore")
            if c in CHAR_MAP:
                if debug: print(f"[KEY] {c} -> {CHAR_MAP[c]}")
                ctrl.toggle(CHAR_MAP[c]); continue
            if ch == b"\x1b":
                d = read_esc_seq()
                if not d:
                    if debug: print("[KEY] Esc"); stop.set(); break
                if d in ESC_MAP:
                    if debug:
                        nms = {b"A":"Up",b"B":"Down",b"C":"Right",b"D":"Left"}
                        print(f"[KEY] Arrow {nms.get(d,chr(d[0]))} -> {ESC_MAP[d]}")
                    ctrl.toggle(ESC_MAP[d])
                continue
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="/dev/ttyUSB0")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--speed", type=int, default=120)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    try: import serial as _ser
    except: print("pyserial not installed"); sys.exit(1)
    ser = None
    if not args.dry_run:
        try: ser = _ser.Serial(args.port, args.baud, timeout=0.1); print(f"Serial: {args.port} @ {args.baud}")
        except Exception as e: print(f"Failed: {e}"); sys.exit(1)
    else: print("DRY-RUN mode")
    def send(cmd):
        if ser: ser.write((cmd + "\r\n").encode("ascii")); ser.flush()
        print(f"  TX: {cmd}")
    camera = None; cv2 = None
    if not args.no_camera:
        try:
            from RaspberryPi.vision.camera import create_camera as _cam
            from RaspberryPi.vision.config import CameraConfig
            camera = _cam(CameraConfig(backend="picamera2")); camera.open()
            import cv2 as _cv2; cv2 = _cv2; print("Camera: picamera2 640x480")
        except Exception as e: print(f"Camera failed: {e}")
    ctrl = CarCtrl(send, args.speed)
    should_stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: should_stop.set())
    print(); print("  I=前 K=后 J=左 L=右   Q=左旋 E=右旋   光标=移动")
    print("  Space=急停  Esc=退出")
    print()
    kb = threading.Thread(target=key_reader, args=(ctrl, should_stop, args.debug), daemon=True)
    kb.start()
    try:
        while not should_stop.is_set():
            ctrl.tick()
            if camera is not None and cv2 is not None:
                try:
                    frame = camera.read(); cv2.imshow("CyberPet Camera", frame.image)
                    if cv2.waitKey(1) & 0xFF == ord("q"): should_stop.set(); break
                except: pass
            time.sleep(0.01)
    finally:
        ctrl.stop()
        if ser: ser.close()
        if camera: camera.release()
        if cv2: cv2.destroyAllWindows()
        print(); print("Exited.")

if __name__ == "__main__": main()