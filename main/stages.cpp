#include "stages.hpp"

#include "board_pins.hpp"
#include "locator.hpp"
#include "oled.hpp"
#include "pir.hpp"
#include "radio.hpp"
#include "servo.hpp"
#include "vision.hpp"

#include <stdio.h>
#include <string.h>

#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "stage";

static int angle_deg = 90;
static bool fast_leg;
static int tracked;
static int misses;
static bool ble_armed;
static char fix_line[20];
static bool has_fix;

static char side_of(const PersonHit &hit) {
    int err = hit.cx - hit.width / 2;
    if (err < -CENTER_X_PX) {
        return 'L';
    }
    if (err > CENTER_X_PX) {
        return 'R';
    }
    return 'M';
}

static void show_debug(const char *stage, char side) {
    char line[20];
    snprintf(line, sizeof(line), "PIR%d %c A%d", pir_active() ? 1 : 0, side, angle_deg);
    oled_show(stage, line);
}

Stage stage_sleep(void) {
    vision_unload();
    ESP_LOGI(TAG, "休眠");
    if (ble_armed) {
        radio_start();
    }
    while (pir_active()) {
        show_debug("SLEEP", '-');
        vTaskDelay(pdMS_TO_TICKS(200));
    }
    while (true) {
        show_debug("SLEEP", '-');
        if (ble_armed && radio_locate_requested()) {
            return Stage::Position;
        }
        if (pir_active()) {
            return Stage::Search;
        }
        vTaskDelay(pdMS_TO_TICKS(200));
    }
}

Stage stage_search(void) {
    vision_load();
    oled_show("SEARCH", has_fix ? fix_line : "");
    int step = fast_leg ? FAST_STEP_DEG : SEARCH_STEP_DEG;
    if (angle_deg >= 180) {
        step = -step;
    }
    bool turned_back = false;
    ESP_LOGI(TAG, "寻人，起点 %d 度，每步 %d 度", angle_deg, step);
    servo_write(angle_deg);
    vTaskDelay(pdMS_TO_TICKS(150));
    for (int n = 0; n < 40; n++) {
        int shot_angle = angle_deg;
        if (!vision_grab()) {
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }
        int next = angle_deg + step;
        bool at_end = next > 180 || next < 0;
        if (!at_end) {
            angle_deg = next;
            servo_write(angle_deg);
        }
        PersonHit hit;
        bool found = vision_infer(&hit);
        show_debug("SEARCH", found ? side_of(hit) : '-');
        if (found) {
            angle_deg = shot_angle;
            servo_write(angle_deg);
            vTaskDelay(pdMS_TO_TICKS(150));
            fast_leg = false;
            tracked = 0;
            misses = 0;
            ESP_LOGI(TAG, "看到人，角度 %d", angle_deg);
            return Stage::Track;
        }
        if (at_end) {
            angle_deg = next > 180 ? 180 : 0;
            if (turned_back) {
                fast_leg = false;
                return Stage::Sleep;
            }
            step = angle_deg == 0 ? SEARCH_STEP_DEG : -SEARCH_STEP_DEG;
            turned_back = true;
            fast_leg = false;
            servo_write(angle_deg);
            vTaskDelay(pdMS_TO_TICKS(150));
        }
    }
    fast_leg = false;
    return Stage::Sleep;
}

Stage stage_track(void) {
    vision_load();
    PersonHit hit;
    if (!vision_person(&hit)) {
        misses++;
        tracked = 0;
        show_debug("TRACK", '-');
        if (misses >= 2) {
            misses = 0;
            tracked = 0;
            return Stage::Search;
        }
        return Stage::Track;
    }
    misses = 0;
    tracked++;
    show_debug("TRACK", side_of(hit));
    ESP_LOGI(TAG, "追踪 %d/%d", tracked, TRACK_FRAMES);
    if (tracked >= TRACK_FRAMES) {
        return Stage::Locate;
    }
    int err = hit.cx - hit.width / 2;
    int delta = PAN_SIGN * err / 16;
    if (delta == 0) {
        delta = err > 0 ? PAN_SIGN : -PAN_SIGN;
    }
    int next = angle_deg + delta;
    if (next < 0 || next > 180) {
        angle_deg = next < 0 ? 0 : 180;
        servo_write(angle_deg);
        fast_leg = true;
        tracked = 0;
        ESP_LOGI(TAG, "到头了，换边寻人");
        return Stage::Search;
    }
    angle_deg = next;
    servo_write(angle_deg);
    return Stage::Track;
}

Stage stage_locate(void) {
    vision_load();
    oled_show("LOCK", "");
    PersonHit hit;
    bool ok = vision_person(&hit);
    if (!ok) {
        tracked = 0;
        return Stage::Track;
    }
    ble_armed = true;
    ESP_LOGI(TAG, "定位完成，释放权重");
    return Stage::Sleep;
}

Stage stage_position(void) {
    vision_load();
    oled_show("POS", "");
    int base = angle_deg;
    servo_write(base);
    vTaskDelay(pdMS_TO_TICKS(200));
    PersonHit first;
    bool got_first = vision_person(&first);
    int nudged = base + 8;
    if (nudged > 180) {
        nudged = base - 8;
    }
    servo_write(nudged);
    vTaskDelay(pdMS_TO_TICKS(200));
    PersonHit second;
    bool got_second = vision_person(&second);
    servo_write(base);
    angle_deg = base;

    if (!got_first && !got_second) {
        vision_unload();
        oled_show("POS", "LOST");
        ESP_LOGW(TAG, "摆动时没有人");
        return Stage::Sleep;
    }
    SphereFix fix;
    if (got_first && got_second) {
        fix = locator_average(locator_measure(first, base), locator_measure(second, nudged));
    } else if (got_first) {
        fix = locator_measure(first, base);
    } else {
        fix = locator_measure(second, nudged);
    }
    char wire[96];
    locator_format(fix, fix_line, sizeof(fix_line), wire, sizeof(wire));
    has_fix = true;
    vision_unload();
    oled_show("POS", fix_line);
    radio_send(wire);
    ESP_LOGI(TAG, "%s", wire);
    return Stage::Sleep;
}
