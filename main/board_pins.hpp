#pragma once

// 引脚集中在这里。摄像头排线在板内，不在这张表里。
#define PIN_OLED_SCL 2
#define PIN_OLED_SDA 42
#define PIN_PIR 1
#define PIN_SERVO 21

#define OLED_ADDR 0x3C

// 人在画面右边时，舵机角度增加。装反了就把这里改成 -1。
#define PAN_SIGN 1

// 画面中心的容差，单位像素。320 宽的图上，左右差 28 像素以内算居中。
#define CENTER_X_PX 28
#define CENTER_Y_PX 40
// 追踪中连续看到人这么多帧就结束，不要求已经转到正中。
#define TRACK_FRAMES 5

// 寻人每次转 30 度。识别上一张静止照片时，舵机已经在往下一格走。
#define SEARCH_STEP_DEG 30
#define FAST_STEP_DEG 30
