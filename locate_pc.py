# 连接板子蓝牙 Tracker，发送 LOC，打印返回的坐标。
# 板子要先完成一次定位并回到休眠，这时才会开蓝牙。
# 运行：py D:\libraryHelper\esp32_person_detect\locate_pc.py

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

from bleak import BleakClient, BleakScanner

NAME = "Tracker"
CHAR_UUID = "0000fff1-0000-1000-8000-00805f9b34fb"


def on_notify(_handle, data):
    text = data.decode("utf-8", errors="replace").strip()
    print("板子：", text)


async def main():
    print("正在找 Tracker ...")
    device = await BleakScanner.find_device_by_name(NAME, timeout=12)
    if device is None:
        print("没找到 Tracker。先让板子定位完成并回到休眠，屏幕应是 SLEEP。")
        return
    print("已看到", device.address)
    async with BleakClient(device) as client:
        await client.start_notify(CHAR_UUID, on_notify)
        print("已连接。按回车发送 LOC，输入 q 退出。")
        while True:
            line = await asyncio.to_thread(input, "> ")
            if line.strip().lower() == "q":
                break
            await client.write_gatt_char(CHAR_UUID, b"LOC", response=True)
            await asyncio.sleep(8)


if __name__ == "__main__":
    asyncio.run(main())
