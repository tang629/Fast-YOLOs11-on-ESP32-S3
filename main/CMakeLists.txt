idf_component_register(
    SRCS app_main.cpp oled.cpp servo.cpp pir.cpp vision.cpp locator.cpp radio.cpp stages.cpp
    INCLUDE_DIRS .
    REQUIRES coco_detect esp32-camera esp_timer esp_driver_i2c esp_driver_rmt esp_driver_gpio nvs_flash bt)
