#include "locator.hpp"

#include <math.h>
#include <stdio.h>

static constexpr float kPi = 3.1415926f;
static constexpr float kHFovDeg = 66.f;
static constexpr float kVFovDeg = 50.f;
static constexpr float kPersonHeightM = 1.60f;

static float focal_px(int pixels, float fov_deg) {
    float half = fov_deg * 0.5f * kPi / 180.f;
    return (pixels * 0.5f) / tanf(half);
}

SphereFix locator_measure(const PersonHit &hit, int servo_deg) {
    float box_h = (float)(hit.y2 - hit.y1);
    if (box_h < 8.f) {
        box_h = 8.f;
    }
    float f_h = focal_px(hit.width, kHFovDeg);
    float f_v = focal_px(hit.height, kVFovDeg);
    SphereFix fix = {};
    fix.r_m = kPersonHeightM * f_v / box_h;
    fix.az_deg = (servo_deg - 90.f) + ((hit.cx - hit.width / 2.f) / f_h) * (180.f / kPi);
    fix.el_deg = -((hit.cy - hit.height / 2.f) / f_v) * (180.f / kPi);
    float az = fix.az_deg * kPi / 180.f;
    float el = fix.el_deg * kPi / 180.f;
    fix.x_m = fix.r_m * cosf(el) * cosf(az);
    fix.y_m = fix.r_m * cosf(el) * sinf(az);
    fix.z_m = fix.r_m * sinf(el);
    return fix;
}

SphereFix locator_average(const SphereFix &a, const SphereFix &b) {
    SphereFix fix = a;
    fix.r_m = (a.r_m + b.r_m) * 0.5f;
    fix.az_deg = (a.az_deg + b.az_deg) * 0.5f;
    fix.el_deg = (a.el_deg + b.el_deg) * 0.5f;
    float az = fix.az_deg * kPi / 180.f;
    float el = fix.el_deg * kPi / 180.f;
    fix.x_m = fix.r_m * cosf(el) * cosf(az);
    fix.y_m = fix.r_m * cosf(el) * sinf(az);
    fix.z_m = fix.r_m * sinf(el);
    return fix;
}

void locator_format(const SphereFix &fix, char *oled, int oled_len, char *wire, int wire_len) {
    snprintf(oled, oled_len, "%.1fm %d %d", fix.r_m, (int)fix.az_deg, (int)fix.el_deg);
    snprintf(wire, wire_len, "r=%.2f,az=%.1f,el=%.1f,x=%.2f,y=%.2f,z=%.2f",
             fix.r_m, fix.az_deg, fix.el_deg, fix.x_m, fix.y_m, fix.z_m);
}
