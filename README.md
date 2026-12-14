# 边缘AI系统加速

ESP32-S3 加速 YOLO11s

## 摘要

在嵌入式芯片上运行神经网络是目前边缘 AI 很火的方向。但是由于硬件受限，嵌入式无法较快地跑参数较大模型，导致总是需要在延迟和准确率之间进行取舍。

通过对芯片手册的研读，发现目前很多嵌入式芯片提供了片上 SRAM、PSRAM 等等各种不同的存储介质。利用这些存储介质的特性优化神经网络，可以进行很好效果的加速。

实验在 ESP32-S3 上跑 YOLO11s（int8，输入 320×320，权重 9.67 MB）。模型和输入尺寸没有改。初始档是未经优化的原来版本，双核大约 34800 ms。同一份权重，最终优化到 3638 ms。

## ESP32 硬件架构介绍

CPU 里是 CPU0 和 CPU1，都是 240 MHz。片内 SRAM 贴在 CPU 旁边，512 KB，地址可以直接读写，不进 D-cache。往外先经过 64 KB 的数据缓存，再上 MSPI。PSRAM 和 Flash 都挂在这一条总线上，Flash 更远，读得也更慢。CPU0 和 CPU1 出去用的是同一条口。

<img src="figures/memory.svg" alt="离 CPU 越远越慢，块越大容量越大" width="1100"/>

一帧里面，权重不整份搬进 PSRAM。`coco_detect.cpp` 里 `load_model(false)` 关掉参数拷贝，计算用的是 `coco_det` 分区的映射地址。当前这一组权重才拷进片内 SRAM。

```mermaid
flowchart TD
  A["OV3660 取一帧 JPEG"] --> B["JPEG 写在 PSRAM"]
  B --> C["解码，缩放到 320×320"]
  C --> D["激活留在 PSRAM"]
  E["Flash 上当前一组权重"] --> F["拷进片内 SRAM"]
  D --> G["CPU 乘加"]
  F --> G
  G --> H["串口送出检测框"]

  classDef cam fill:#f8fafc,stroke:#334155,color:#0f172a
  classDef psram fill:#f0fdf4,stroke:#166534,color:#14532d
  classDef flash fill:#f5f3ff,stroke:#5b21b6,color:#4c1d95
  classDef sram fill:#fff7ed,stroke:#c2410c,color:#7c2d12
  classDef cpu fill:#0f172a,stroke:#0f172a,color:#f8fafc
  classDef out fill:#fdf2f8,stroke:#9d174d,color:#831843
  class A cam
  class B,C,D psram
  class E flash
  class F sram
  class G cpu
  class H out
```

串口帧是 12 字节头：`FRM1`，4 字节小端 JPEG 长度，4 字节小端文本长度。文本开头是 `ms,load,comp,copy,fall`，后面每行一个框：`类别,分数×100,x1,y1,x2,y2,名字`。二进制不走 printf，免得 `0x0A` 被改成 CRLF。

## 初始档：约 34800 ms

初始档就是未经优化的原来版本，循环还是库里自带的。单核 59185 ms，两个 CPU 一起算大约 34800 ms。

一层卷积要交出一张新图，上一层的输出就是这一层的输入。原来不是先读完整张输入、再单独读权重，而是对着输出一个点一个点写：一行从左到右，写完换下一行。每写一个点，同时读输入上对应的一小窗，并把这一层权重再过一遍。输出有多少个点，权重就被重读多少次。

model.5 上，输入 40×40，每点 256 个数，核 3×3、步长 2，输出 20×20。写下一点时，输入窗口只挪两格，576 KB 权重却整份再读。400 个点大约读 400 遍。缓存只有 64 KB，读进来的权重马上被挤掉。

Flash 大约 17 MB/s。576 KB 只读一遍约 30 多毫秒，整份 9.67 MB 约 0.6 秒。实测是几十秒，不是这 9.67 MB 已经把口喂满，是同一批数据反复读。还没到带宽极限。

## 优化过的档：4906 ms

从大约 34800 ms 掉到 4906 ms，乘加器没换，掉的是上一节那种重复读。

这一档把外层改成按输出通道分组。16 个输出通道为一组，一组权重 3×3×256×16 = 36 KB，小于 64 KB。这一组先从 Flash 读进缓存，然后把整张 20×20 的图算完，中间不再回 Flash。16 组加起来仍是 576 KB，但只读一遍，不是 400 遍。32 个通道是 72 KB，又会挤出缓存，所以一组停在 16。

组内不改。NHWC 下一个像素的通道是连在一起的，缓存一行 64 字节正好是这个像素的 64 个通道。汇编把这一个像素的通道算完，16 路累加器留在寄存器里，再去下一个像素。要是改成先在整张图上只算 16 个输入通道，一行里只用掉 16 字节，累加器还得中途存回内存，单核会慢到大约 5.8 秒。

```cpp
// conv_loop_pie() 里，一组走完整张图
const int groups = args.n_div_x;
const int group_elems = args.filter_height * args.filter_width * args.filter_c * lanes;
for (int g = 0; g < groups; ++g) {
    args.n_div_x = 1;
    args.output_channel = lanes;  // 16
    args.filter_element = conv_ptr_add(filter0, g * group_elems, filt_bytes);
    // 这一档滤波指针仍在 Flash 映射上，然后整张图算完
    conv_loop_pie_map(args, body, border, feat_bytes, filt_bytes);
}
```

这一档单核 4906 ms。两个 CPU 各算上下半张是 4839 ms，和单核同一条线。两边抢的是同一块缓存、同一条 Flash、同一条 PSRAM。

## 最终优化的档：3638 ms

36 KB 权重加上 model.5 一个 3×3 窗口的激活（大约 3×40×256 = 30 KB）超过 64 KB。优化过的档里这两边挤在同一块缓存里，总有一边被换回 Flash 或 PSRAM。

片内 SRAM 不进数据缓存。当前这一组不超过 48 KB 时，从 Flash 映射拷进 `MALLOC_CAP_INTERNAL`，再把滤波指针改到这块缓冲上。计算读权重走片内地址，64 KB 缓存留给 PSRAM 里的激活。

```cpp
// stage_filter_heap()
if (g_wheap_cap < nbytes) {
    g_wheap = heap_caps_aligned_alloc(16, nbytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_wheap_cap = g_wheap != nullptr ? nbytes : 0;
}
memcpy(g_wheap, args.filter_element, nbytes);
args.filter_element = g_wheap;
args.filter_element_unaligned = g_wheap;
```

分组循环里，默认路径会先做这次拷贝，再按行去读 PSRAM 上的激活：

```cpp
} else if (g_stage_weights) {
    stage_filter_heap(args, group_elems * filt_bytes);
}
// ...
compute_psram_row(args, body, border, feat_bytes, oy, input0);
```

入口在 `vision.cpp`，每帧推理前固定成最终优化的档：`skip_dma = 1`，`stage_weights = 1`，`use_dual = 0`，`plan = 0`。

```cpp
conv_try_set(1, 1, 0);
conv_plan_set(0);
```

一组 36 KB 的拷贝大约 2 ms，整网复制大约半秒。墙钟从 4906 ms 到 3638 ms，少掉的 1.3 秒比这半秒多，多出来的是激活少了未命中。

输入行也搬进片内试过。卷积本身可以到 1644 ms，墙钟仍是 3644 ms。model.5 整张输入 40×40×256 = 400 KB，推理时片内最大空闲块大约 54 KB，装得下这一组权重，装不下整张输入。每一组输出都要把同一批行再搬一次，省下的计算被搬运补回去。

两个 CPU 一起算这一档是 4849 ms。CPU0 先把权重组放进片内，两边再各算半张。权重已经不占缓存，激活仍从同一条 PSRAM 口进来。

后来又试过用另一个核预取下一块激活，或者两个核边算边发异步搬运。墙钟停在 3.6 秒到 4.8 秒。要预取的块要么太小，藏不住；要么太大，把正在用的权重或激活赶出缓存。这些路径还留在 `dl_base_conv_loop.cpp` 里，`plan = 0` 不会走到。

## 如何配置

ESP-IDF 5.3 及以上。esp-dl 是 3.3.13，改过的源码在 `managed_components/espressif__esp-dl`。这个目录要一起提交。删掉再让组件管理器下载，回来的是没改过的上游。

线插在标着 COM 的口上，串口 115200。RGB 灯在 GPIO48，检测程序不碰它。摄像头排线焊在板内。屏幕、红外、舵机不在这条计时路径上：屏幕 SCL/SDA 是 GPIO2/GPIO42，红外 OUT 是 GPIO1，舵机信号是 GPIO21。

仓库里的 `sdkconfig` 就是量这三档时的配置。没有 `sdkconfig` 的机器会用 `sdkconfig.defaults`：

- Flash 16 MB，DIO，80 MHz
- 分区表 `partitions.csv`。`coco_det` 从 `0x310000` 起，大小 `0xCF0000`
- CPU 240 MHz，优化选 Performance
- 八线 PSRAM，80 MHz
- 数据缓存 64 KB，行 64 字节
- 模型勾选 `coco_detect_yolo11n_320_s8_v1`（文件名带 n，包的是 320 输入的 YOLO11s），位置选 flash_partition

```bash
idf.py set-target esp32s3
idf.py build
idf.py -p COM3 flash monitor
```

端口按设备管理器里的实际编号改。`flash` 会把程序写进 `factory`，并把 `components/coco_detect/models/s3/coco_detect_yolo11s_320_s8_v1.espdl` 写进 `coco_det`。

日志里应有 `权重留在 Flash`。每帧文本第一行是 `ms,<毫秒>`，这一档大约 3600 多。`app_main` 把看门狗放到 300 秒，否则一帧卷积会被当成卡死。

## 改了哪些文件

应用：

| 文件 | 内容 |
| --- | --- |
| `partitions.csv` | 划出 `coco_det`，9.67 MB 权重单独放 Flash |
| `sdkconfig`、`sdkconfig.defaults` | 16 MB Flash、八线 PSRAM、64 KB 数据缓存、320 的 YOLO11s、权重走分区 |
| `components/coco_detect/coco_detect.cpp` | `param_copy = false`。只有 `conv_use_dual()` 为真才双核，默认单核 |
| `main/vision.cpp` | 取 JPEG、解码、计时、按 `FRM1` 送出。推理前 `conv_try_set(1, 1, 0)` |
| `main/app_main.cpp` | 加载模型，放宽看门狗，循环取帧 |

esp-dl（上游提交 `6d3c4da`）里改的是调度，像素内部的汇编没动：

| 文件 | 内容 |
| --- | --- |
| `dl/base/dl_base_conv_loop.cpp` | 16 通道一组，`stage_filter_heap()` 把这一组拷进片内。后面试过的搬运还在文件里，默认不走 |
| `dl/module/include/dl_module_conv.hpp` | 双核时两个核锁步同一组，各算一半行。深度卷积留在调用核上顺序做 |
| `dl/module/src/dl_module_base.cpp` | 双核工人栈改成 16384 字节。8192 时卷积栈会写坏搬运用的静态区 |
| `dl/base/dl_base_conv_args.hpp` | 按高度把一层切成上下两半，给 3×3 留一行重叠。给双核测量用，默认单核不走 |
