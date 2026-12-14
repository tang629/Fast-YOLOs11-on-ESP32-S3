#include "servo.hpp"

#include "board_pins.hpp"

#include "driver/gpio.h"
#include "driver/rmt_encoder.h"
#include "driver/rmt_tx.h"
#include "esp_log.h"

static const char *TAG = "servo";
static rmt_channel_handle_t channel;
static rmt_encoder_handle_t encoder;
static bool started;
static int angle_now;

void servo_init(void) {
    rmt_tx_channel_config_t channel_cfg = {};
    channel_cfg.gpio_num = (gpio_num_t)PIN_SERVO;
    channel_cfg.clk_src = RMT_CLK_SRC_DEFAULT;
    channel_cfg.resolution_hz = 1000000;
    channel_cfg.mem_block_symbols = 48;
    channel_cfg.trans_queue_depth = 1;
    ESP_ERROR_CHECK(rmt_new_tx_channel(&channel_cfg, &channel));
    rmt_copy_encoder_config_t encoder_cfg = {};
    ESP_ERROR_CHECK(rmt_new_copy_encoder(&encoder_cfg, &encoder));
    ESP_ERROR_CHECK(rmt_enable(channel));
    gpio_sleep_sel_dis((gpio_num_t)PIN_SERVO);
    servo_write(90);
    ESP_LOGI(TAG, "舵机在 GPIO%d", PIN_SERVO);
}

void servo_write(int angle) {
    if (angle < 0) {
        angle = 0;
    }
    if (angle > 180) {
        angle = 180;
    }
    angle_now = angle;
    uint32_t pulse_us = 500 + (uint32_t)angle * 2000 / 180;
    rmt_symbol_word_t symbol = {};
    symbol.duration0 = pulse_us;
    symbol.level0 = 1;
    symbol.duration1 = 20000 - pulse_us;
    symbol.level1 = 0;
    if (started) {
        ESP_ERROR_CHECK(rmt_disable(channel));
        ESP_ERROR_CHECK(rmt_enable(channel));
    }
    rmt_transmit_config_t tx_cfg = {};
    tx_cfg.loop_count = -1;
    ESP_ERROR_CHECK(rmt_transmit(channel, encoder, &symbol, sizeof(symbol), &tx_cfg));
    started = true;
}

int servo_angle(void) {
    return angle_now;
}
