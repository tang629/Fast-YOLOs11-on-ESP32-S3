# 读 COM3 上的画面和全部检测框，画出来并在终端打印。
# 运行：py D:\libraryHelper\esp32_person_detect\watch_det.py

import struct
import sys
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import serial
from PIL import Image, ImageDraw, ImageTk
import tkinter as tk

PORT = "COM3"
BAUD = 115200


def read_exact(ser, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            raise TimeoutError("串口超时")
        buf += chunk
    return bytes(buf)


def sync_frame(ser):
    window = b""
    while True:
        byte = ser.read(1)
        if not byte:
            continue
        window = (window + byte)[-4:]
        if window == b"FRM1":
            return


def parse_dets(text):
    infer_ms = None
    dets = []
    for line in text.splitlines():
        if line.startswith("ms,"):
            infer_ms = int(line.split(",", 1)[1])
            continue
        parts = line.split(",", 6)
        if len(parts) != 7:
            continue
        cat, score, x1, y1, x2, y2, name = parts
        dets.append((int(cat), int(score), int(x1), int(y1), int(x2), int(y2), name))
    return infer_ms, dets


def main():
    root = tk.Tk()
    root.title("YOLO11s")
    panel = tk.Label(root)
    panel.pack()
    status = tk.Label(root, text="等待画面")
    status.pack()
    photo = {"img": None}

    ser = serial.Serial(PORT, BAUD, timeout=3)
    print("已打开", PORT, BAUD)

    def tick():
        try:
            sync_frame(ser)
            jpg_len, text_len = struct.unpack("<II", read_exact(ser, 8))
            jpg = read_exact(ser, jpg_len)
            text = read_exact(ser, text_len).decode("utf-8", errors="replace") if text_len else ""
        except TimeoutError:
            root.after(20, tick)
            return
        infer_ms, dets = parse_dets(text)
        image = Image.open(BytesIO(jpg)).convert("RGB")
        draw = ImageDraw.Draw(image)
        delay = f"infer {infer_ms} ms" if infer_ms is not None else "infer ?"
        draw.text((4, 4), delay, fill="yellow")
        print(delay)
        lines = [delay]
        for cat, score, x1, y1, x2, y2, name in dets:
            draw.rectangle((x1, y1, x2, y2), outline="red", width=2)
            draw.text((x1, max(0, y1 - 12)), f"{name} {score}", fill="red")
            line = f"{cat} {name} {score} {x1},{y1},{x2},{y2}"
            lines.append(line)
            print(line)
        if len(lines) == 1:
            print("none")
            lines.append("none")
        status.config(text="\n".join(lines))
        photo["img"] = ImageTk.PhotoImage(image)
        panel.config(image=photo["img"])
        root.after(1, tick)

    root.after(1, tick)
    root.mainloop()


if __name__ == "__main__":
    main()
