#include "vision.hpp"

#include "coco_detect.hpp"
#include "oled.hpp"
#include "pir.hpp"
#include "radio.hpp"

#include <stdio.h>
#include <string.h>

#include "dl_image_jpeg.hpp"
#include "esp_rom_uart.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "vision";
static char s_text[2048];

extern "C" void conv_time_reset(void);
extern "C" void conv_time_get(int *wait_ms, int *comp_ms, int *copy_ms, int *fall_ms);
extern "C" void conv_dma_set_piece(int piece);
extern "C" void conv_try_set(int skip_dma, int stage_weights, int use_dual);
extern "C" void conv_strip_get(int *h, int *kb, int *ping);
extern "C" void conv_plan_set(int plan);
extern "C" void conv_pref_quiesce(void);
extern "C" void conv_slot_get(int *win, int *full, int *free_kb, int *big_kb);

static const char *coco_name(int id) {
    static const char *names[] = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
        "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
        "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
        "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
    };
    if (id < 0 || id >= 80) {
        return "?";
    }
    return names[id];
}
static COCODetect *detect;
static bool camera_ready;
static dl::image::img_t held;

static void held_free(void) {
    if (held.data != nullptr) {
        heap_caps_free(held.data);
        held.data = nullptr;
    }
}

static void camera_init(void) {
    camera_config_t config = {};
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = 11;
    config.pin_d1 = 9;
    config.pin_d2 = 8;
    config.pin_d3 = 10;
    config.pin_d4 = 12;
    config.pin_d5 = 18;
    config.pin_d6 = 17;
    config.pin_d7 = 16;
    config.pin_xclk = 15;
    config.pin_pclk = 13;
    config.pin_vsync = 6;
    config.pin_href = 7;
    config.pin_sccb_sda = 4;
    config.pin_sccb_scl = 5;
    config.pin_pwdn = -1;
    config.pin_reset = -1;
    config.xclk_freq_hz = 20000000;
    config.frame_size = FRAMESIZE_QVGA;
    config.pixel_format = PIXFORMAT_JPEG;
    config.grab_mode = CAMERA_GRAB_LATEST;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.jpeg_quality = 12;
    config.fb_count = 2;
    config.sccb_i2c_port = 0;

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "摄像头初始化失败: 0x%x", err);
        return;
    }
    camera_ready = true;
    sensor_t *sensor = esp_camera_sensor_get();
    ESP_LOGI(TAG, "摄像头芯片 ID: 0x%x", sensor->id.PID);
}

void vision_open_camera(void) {
    if (camera_ready) {
        return;
    }
    camera_init();
}

void vision_load(void) {
    if (detect != nullptr) {
        return;
    }
    vision_open_camera();
    ESP_LOGI(TAG, "从 Flash 加载权重，PSRAM 剩余 %u KB",
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    int64_t t0 = esp_timer_get_time();
    detect = new COCODetect(COCODetect::YOLO11N_320_S8_V1, false);
    int ms = (int)((esp_timer_get_time() - t0) / 1000);
    ESP_LOGI(TAG, "权重留在 Flash，加载用时 %d ms，剩余 %u KB",
             ms, (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
}

void vision_unload(void) {
    held_free();
    if (detect == nullptr) {
        return;
    }
    delete detect;
    detect = nullptr;
    ESP_LOGI(TAG, "权重已移出 PSRAM，剩余 %u KB",
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
}

bool vision_loaded(void) {
    return detect != nullptr;
}

bool vision_grab(void) {
    held_free();
    if (!camera_ready) {
        return false;
    }
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb == nullptr || fb->len < 2 || fb->buf[0] != 0xFF || fb->buf[1] != 0xD8) {
        if (fb != nullptr) {
            esp_camera_fb_return(fb);
        }
        return false;
    }
    dl::image::jpeg_img_t jpeg = {.data = fb->buf, .data_len = fb->len};
    held = dl::image::sw_decode_jpeg(jpeg, dl::image::DL_IMAGE_PIX_TYPE_RGB888);
    esp_camera_fb_return(fb);
    return held.data != nullptr;
}

static void uart_write_all(const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    // 控制台没有安装 UART 驱动，uart_write_bytes 会直接失败。
    // 这里按字节写入 FIFO，也不经过 printf，避免 0x0A 被改成 CRLF。
    for (size_t i = 0; i < len; i++) {
        esp_rom_output_tx_one_char(p[i]);
    }
}

void vision_stream_frame(void) {
    if (detect == nullptr || !camera_ready) {
        return;
    }
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb == nullptr || fb->len < 2 || fb->buf[0] != 0xFF || fb->buf[1] != 0xD8) {
        if (fb != nullptr) {
            esp_camera_fb_return(fb);
        }
        return;
    }
    uint8_t *jpg = static_cast<uint8_t *>(heap_caps_malloc(fb->len, MALLOC_CAP_SPIRAM));
    if (jpg == nullptr) {
        esp_camera_fb_return(fb);
        return;
    }
    memcpy(jpg, fb->buf, fb->len);
    uint32_t jpg_len = fb->len;
    esp_camera_fb_return(fb);

    dl::image::jpeg_img_t jpeg = {.data = jpg, .data_len = jpg_len};
    dl::image::img_t img = dl::image::sw_decode_jpeg(jpeg, dl::image::DL_IMAGE_PIX_TYPE_RGB888);
    if (img.data == nullptr) {
        heap_caps_free(jpg);
        return;
    }
    char *text = s_text;
    size_t used = 0;
    conv_try_set(1, 1, 0);
    conv_plan_set(0);
    conv_pref_quiesce();
    conv_time_reset();
    int64_t t0 = esp_timer_get_time();
    auto &results = detect->run(img);
    int infer_ms = (int)((esp_timer_get_time() - t0) / 1000);
    int wait_ms = 0;
    int comp_ms = 0;
    int copy_ms = 0;
    int fall_ms = 0;
    int slot_win = 0;
    int slot_full = 0;
    int free_kb = 0;
    int big_kb = 0;
    conv_time_get(&wait_ms, &comp_ms, &copy_ms, &fall_ms);
    conv_slot_get(&slot_win, &slot_full, &free_kb, &big_kb);
    int head = snprintf(text, sizeof(s_text),
                        "try,touch\nms,%d\nload,%d\ncomp,%d\ncopy,%d\nfall,%d\nwin,%d\nfree,%d\nbig,%d\n", infer_ms,
                        wait_ms, comp_ms, copy_ms, fall_ms, slot_win, free_kb, big_kb);
    if (head > 0) {
        used = static_cast<size_t>(head);
    }
    for (const auto &res : results) {
        int n = snprintf(text + used, sizeof(s_text) - used, "%d,%d,%d,%d,%d,%d,%s\n", res.category,
                         (int)(res.score * 100), res.box[0], res.box[1], res.box[2], res.box[3],
                         coco_name(res.category));
        if (n < 0 || used + static_cast<size_t>(n) >= sizeof(s_text)) {
            break;
        }
        used += static_cast<size_t>(n);
    }
    conv_try_set(1, 1, 0);
    conv_plan_set(0);
    uint32_t text_len = used;
    uint8_t hdr[12] = {'F', 'R', 'M', '1'};
    memcpy(hdr + 4, &jpg_len, 4);
    memcpy(hdr + 8, &text_len, 4);
    uart_write_all(hdr, sizeof(hdr));
    uart_write_all(jpg, jpg_len);
    if (text_len > 0) {
        uart_write_all(text, text_len);
    }
    heap_caps_free(img.data);
    heap_caps_free(jpg);
}

bool vision_infer(PersonHit *hit) {
    if (detect == nullptr || hit == nullptr || held.data == nullptr) {
        held_free();
        return false;
    }
    dl::image::img_t img = held;
    held.data = nullptr;

    auto &results = detect->run(img);
    const dl::detect::result_t *best = nullptr;
    const dl::detect::result_t *top = nullptr;
    for (const auto &res : results) {
        if (top == nullptr || res.score > top->score) {
            top = &res;
        }
        if (res.category != 0) {
            continue;
        }
        if (best == nullptr || res.score > best->score) {
            best = &res;
        }
    }
    char line[80];
    if (top == nullptr) {
        snprintf(line, sizeof(line), "det none");
    } else {
        snprintf(line, sizeof(line), "det %d %s %d %d %d %d %d", top->category, coco_name(top->category),
                 (int)(top->score * 100), top->box[0], top->box[1], top->box[2], top->box[3]);
    }
    radio_send(line);
    bool found = best != nullptr;
    if (found) {
        hit->x1 = best->box[0];
        hit->y1 = best->box[1];
        hit->x2 = best->box[2];
        hit->y2 = best->box[3];
        hit->cx = (hit->x1 + hit->x2) / 2;
        hit->cy = (hit->y1 + hit->y2) / 2;
        hit->width = img.width;
        hit->height = img.height;
        hit->score = (int)(best->score * 100);
    }
    heap_caps_free(img.data);
    return found;
}

bool vision_person(PersonHit *hit) {
    if (!vision_grab()) {
        return false;
    }
    return vision_infer(hit);
}
