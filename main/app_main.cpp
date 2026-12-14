#include "vision.hpp"

#include "esp_log.h"
#include "esp_task_wdt.h"

static const char *TAG = "app";

extern "C" void app_main(void) {
    vision_open_camera();
    vision_load();
    if (!vision_loaded()) {
        ESP_LOGE(TAG, "模型没有加载");
        return;
    }
    // 一帧卷积可能超过默认看门狗。默认路径是单核：16 个输出通道一组，当前组权重放进片内。
    esp_task_wdt_config_t wdt = {
        .timeout_ms = 300000,
        .idle_core_mask = 0,
        .trigger_panic = false,
    };
    esp_task_wdt_reconfigure(&wdt);
    ESP_LOGI(TAG, "infer single-core, weights staged in SRAM");
    while (true) {
        esp_log_level_set("*", ESP_LOG_NONE);
        vision_stream_frame();
        esp_log_level_set("*", ESP_LOG_INFO);
    }
}
