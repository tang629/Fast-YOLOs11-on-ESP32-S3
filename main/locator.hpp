#pragma once

#include "vision.hpp"

struct SphereFix {
    float r_m;
    float az_deg;
    float el_deg;
    float x_m;
    float y_m;
    float z_m;
};

SphereFix locator_measure(const PersonHit &hit, int servo_deg);
SphereFix locator_average(const SphereFix &a, const SphereFix &b);
void locator_format(const SphereFix &fix, char *oled, int oled_len, char *wire, int wire_len);
