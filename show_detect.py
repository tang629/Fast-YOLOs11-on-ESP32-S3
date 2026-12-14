# 接收摄像头原图和检测框，画在窗口里。
# 先关掉 idf.py monitor，否则 COM7 会被占用。
# 安装：py -m pip install pyserial pillow
# 运行：py D:\libraryHelper\esp32_person_detect\show_detect.py COM7

import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import serial
from PIL import Image, ImageDraw, ImageTk
import tkinter as tk
import io

PORT = "COM7"
BAUD = 115200
MAGIC = b"FRME"


def sync_magic(ser):
    window = b""
    while True:
        byte = ser.read(1)
        if not byte:
            continue
        window = (window + byte)[-4:]
        if window == MAGIC:
            return


def read_exact(ser, size):
    data = b""
    while len(data) < size:
        chunk = ser.read(size - len(data))
        if not chunk:
            return None
        data += chunk
    return data


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else PORT
    root = tk.Tk()
    root.title("摄像头原图")
    label = tk.Label(root)
    label.pack()
    status = tk.Label(root, text="等待画面")
    status.pack()
    root.update()

    while True:
        try:
            ser = serial.Serial(port, BAUD, timeout=2)
        except serial.SerialException as err:
            status.config(text="端口打不开，先关掉串口监视器：%s" % err)
            root.update()
            time.sleep(1)
            continue
        print("已连接", port)
        try:
            while True:
                sync_magic(ser)
                header = read_exact(ser, 12)
                if header is None:
                    continue
                jpeg_len, width, height, count, elapsed_ms = struct.unpack("<IHHHH", header)
                if jpeg_len < 100 or jpeg_len > 200000 or count > 10:
                    continue
                jpeg = read_exact(ser, jpeg_len)
                if jpeg is None or jpeg[:2] != b"\xff\xd8":
                    continue
                boxes = []
                for _ in range(count):
                    raw = read_exact(ser, 10)
                    if raw is None:
                        boxes = None
                        break
                    x1, y1, x2, y2, score = struct.unpack("<hhhhH", raw)
                    boxes.append((x1, y1, x2, y2, score))
                if boxes is None:
                    continue

                image = Image.open(io.BytesIO(jpeg)).convert("RGB")
                draw = ImageDraw.Draw(image)
                lines = []
                for index, (x1, y1, x2, y2, score) in enumerate(boxes, start=1):
                    draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=2)
                    draw.text((x1, max(0, y1 - 12)), "%d %d" % (index, score), fill=(255, 0, 0))
                    lines.append("人 %d  分数 %d  左上 %d,%d  右下 %d,%d" % (index, score, x1, y1, x2, y2))
                    print(lines[-1])
                if not lines:
                    text = "无人  画面 %dx%d  用时 %d ms" % (width, height, elapsed_ms)
                else:
                    text = "共 %d 人  画面 %dx%d  用时 %d ms" % (len(lines), width, height, elapsed_ms)
                print(text)
                photo = ImageTk.PhotoImage(image)
                label.configure(image=photo)
                label.image = photo
                status.config(text=text)
                root.update()
        except (serial.SerialException, tk.TclError) as err:
            print("中断：", err)
            time.sleep(1)
        finally:
            ser.close()


if __name__ == "__main__":
    main()
