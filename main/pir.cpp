#include "pir.hpp"

#include "board_pins.hpp"

#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_sleep.h"

static const char *TAG = "pir";

void pir_init(void) {
    gpio_config_t io = {};
    io.pin_bit_mask = 1ULL << PIN_PIR;
    io.mode = GPIO_MODE_INPUT;
    io.pull_up_en = GPIO_PULLUP_DISABLE;
    io.pull_down_en = GPIO_PULLDOWN_DISABLE;
    io.intr_type = GPIO_INTR_DISABLE;
    ESP_ERROR_CHECK(gpio_config(&io));
    ESP_LOGI(TAG, "红外在 GPIO%d", PIN_PIR);
}

bool pir_active(void) {
    return gpio_get_level((gpio_num_t)PIN_PIR) != 0;
}

void pir_light_sleep_until_high(void) {
    if (pir_active()) {
        return;
    }
    ESP_ERROR_CHECK(gpio_wakeup_enable((gpio_num_t)PIN_PIR, GPIO_INTR_HIGH_LEVEL));
    ESP_ERROR_CHECK(esp_sleep_enable_gpio_wakeup());
    ESP_LOGI(TAG, "浅睡眠，等高电平");
    esp_light_sleep_start();
    gpio_wakeup_disable((gpio_num_t)PIN_PIR);
}
