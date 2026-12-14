#include "dl_base_conv2d.hpp"
#include "dl_base_conv_args.hpp"

#include "dl_base_isa.hpp"
#include "dl_compile_config.h"
#include "dl_tool.hpp"
#include "esp_async_memcpy.h"
#include "esp_cache.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#include <cstring>

#include <algorithm>
#include <cstdint>

namespace dl {
namespace base {

static int64_t g_wait_us[2];
static int64_t g_comp_us[2];
static int64_t g_copy_us[2];
static int64_t g_fall_us[2];
static size_t g_dma_piece;
static int g_skip_dma = 1;
static int g_stage_weights;
static int g_use_dual;
static int g_strip_h;
static int g_strip_kb;
static int g_strip_ping;
static int g_strip_rowb;
static int g_heap_kb;
static int g_heap_seen;
static int g_plan;
static int g_slot_win;
static int g_slot_full;

static void note_heap(void)
{
    const int large =
        (int)(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) / 1024);
    const int freekb = (int)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) / 1024);
    if (!g_heap_seen || large < g_heap_kb) {
        g_heap_kb = large;
    }
    if (!g_heap_seen || freekb < g_strip_kb) {
        g_strip_kb = freekb;
    }
    g_heap_seen = 1;
}

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
static void conv_loop_pie_body(
    ConvArgsType &args, conv_pie_fn_t body, int feat_bytes, void *input_ptr, void *output_ptr, int height, int width)
{
    for (int output_y = 0; output_y < height; output_y++) {
        void *input_syx = input_ptr;
        void *output_yx = output_ptr;
        for (int output_x = 0; output_x < width; output_x++) {
            body(output_yx, input_syx, (void *)&args);
            input_syx = conv_ptr_add(input_syx, args.input_stride_x_offset, feat_bytes);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
        }
        input_ptr = conv_ptr_add(input_ptr, args.input_stride_y_offset, feat_bytes);
        output_ptr = conv_ptr_add(output_ptr, args.output_y_offset, feat_bytes);
    }
}

static bool conv_loop_pie_tiled(ConvArgsType &args,
                                conv_pie_fn_t body,
                                int feat_bytes,
                                int filt_bytes,
                                void *input_ptr,
                                void *output_ptr,
                                int height,
                                int width)
{
#if CONFIG_IDF_TARGET_ESP32S3 || CONFIG_IDF_TARGET_ESP32S31
    constexpr int filter_bytes = 16 * 1024;
#else
    constexpr int filter_bytes = 32 * 1024;
#endif
    constexpr int spatial_tile = 32;

    // height/width/pointers are the body rectangle: the full map when there is
    // no pad, or conv_1x1_body_view() after 1x1 pad fill. Stride is already in
    // input_stride_*_offset; do not require stride==1 or reject padding.
    if (!body || !conv_is_1x1(args) || feat_bytes <= 0 || filt_bytes <= 0 || args.input_channel <= 0 || width <= 0 ||
        height <= 0) {
        return false;
    }
    const int lanes = 16 / feat_bytes;
    if (lanes <= 0 || args.input_channel < lanes || args.input_channel % lanes || args.output_channel % lanes ||
        args.c_remainder || args.n_remainder) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(input_ptr) & 15) || (reinterpret_cast<uintptr_t>(output_ptr) & 15)) {
        return false;
    }
    if (args.activation_type != Linear && args.activation_type != ReLU) {
        return false;
    }
#if CONFIG_IDF_TARGET_ESP32S3
    if (args.mac_shift < 0) {
        return false;
    }
#endif

    const int channel_tile = (filter_bytes / filt_bytes / args.input_channel) / lanes * lanes;
    const int pixels = height * width;
    if (channel_tile < lanes || args.output_channel < 2 * channel_tile || pixels < 2) {
        return false;
    }

    const int bias_bytes = (feat_bytes == 1) ? (int)sizeof(int32_t) : (int)sizeof(int64_t);
    const bool per_channel = args.mac_shift == INT_MIN;
    for (int begin = 0; begin < pixels; begin += spatial_tile) {
        const int end = std::min(pixels, begin + spatial_tile);
        for (int channel = 0; channel < args.output_channel; channel += channel_tile) {
            ConvArgsType tile = args;
            tile.output_channel = std::min(channel_tile, args.output_channel - channel);
            tile.n_div_x = tile.output_channel / lanes;
            tile.filter_element = conv_ptr_add(args.filter_element, channel * args.input_channel, filt_bytes);
            if (args.bias_element) {
                tile.bias_element = conv_ptr_add(args.bias_element, channel, bias_bytes);
            }
            if (per_channel && args.tie_filter_channel_factor) {
                tile.tie_filter_channel_factor = conv_ptr_add(args.tie_filter_channel_factor, channel, feat_bytes);
            }
            for (int pixel = begin; pixel < end; ++pixel) {
                const int y = pixel / width;
                const int x = pixel % width;
                void *in = conv_ptr_add(
                    input_ptr, y * args.input_stride_y_offset + x * args.input_stride_x_offset, feat_bytes);
                void *out =
                    conv_ptr_add(output_ptr, y * args.output_y_offset + x * args.output_x_offset + channel, feat_bytes);
                body(out, in, (void *)&tile);
            }
        }
    }
    return true;
}
#endif

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
static void conv_loop_c_body(ConvArgsType &args,
                             conv_c_mac_fn_t mac_body,
                             conv_c_tail_fn_t tail,
                             void *buffer,
                             int feat_bytes,
                             void *input_ptr,
                             void *output_ptr,
                             int height,
                             int width)
{
    for (int output_y = 0; output_y < height; output_y++) {
        void *input_syx = input_ptr;
        void *output_yx = output_ptr;
        for (int output_x = 0; output_x < width; output_x++) {
            mac_body(buffer, input_syx, args);
            tail(output_yx, buffer, args);
            input_syx = conv_ptr_add(input_syx, args.input_stride_x_offset, feat_bytes);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
        }
        input_ptr = conv_ptr_add(input_ptr, args.input_stride_y_offset, feat_bytes);
        output_ptr = conv_ptr_add(output_ptr, args.output_y_offset, feat_bytes);
    }
}
#endif

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
static void conv_loop_pie_grid(
    ConvArgsType &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes, int filt_bytes)
{
    void *input_ptr = args.input_element;
    void *output_ptr = args.output_element;
    ConvRegions r = conv_regions(args);

    int filter_h = args.filter_height;
    int filter_w = args.filter_width;
    const void *filter_ptr = args.filter_element;
    void *input_y_real;
    void *input_x_real;
    const void *filter_ptr_y;
    void *output_yx = output_ptr;
    const void *filter_ptr_unaligned = args.filter_element_unaligned;
    const void *filter_ptr_y_unaligned;
    int unaligned_filter_c_n_offset = args.filter_c * filt_bytes;
    int filter_c_n_offset = args.n_div_x ? args.filter_c * (16 / feat_bytes) * filt_bytes : unaligned_filter_c_n_offset;
    int filter_c_n_ptr_offset = filter_c_n_offset / filt_bytes;

    for (size_t output_y = 0; output_y < (size_t)r.n_h_head; output_y++) {
        args.filter_height =
            filter_h - ((args.padding_h_head - (int)output_y * args.stride_y) + args.dilation_h - 1) / args.dilation_h;
        int filter_height_excess = filter_h -
            (args.input_height + (args.padding_h_head - (int)output_y * args.stride_y) + args.dilation_h - 1) /
                args.dilation_h;
        if (filter_height_excess > 0) {
            args.filter_height -= filter_height_excess;
        } else {
            filter_height_excess = 0;
        }

        input_y_real = conv_ptr_add(input_ptr,
                                    args.input_y_offset *
                                        ((args.stride_y * (int)output_y +
                                          (filter_h - args.filter_height - filter_height_excess) * args.dilation_h) -
                                         args.padding_h_head),
                                    feat_bytes);
        filter_ptr_y =
            conv_ptr_add(filter_ptr,
                         (filter_h - args.filter_height - filter_height_excess) * filter_w * filter_c_n_ptr_offset,
                         filt_bytes);
        filter_ptr_y_unaligned =
            conv_ptr_add(filter_ptr_unaligned,
                         (filter_h - args.filter_height - filter_height_excess) * filter_w * args.filter_c,
                         filt_bytes);
        args.filter_n_offset = (filter_w * (filter_h - args.filter_height)) * filter_c_n_offset;
        args.filter_n_offset_unaligned = (filter_w * (filter_h - args.filter_height)) * unaligned_filter_c_n_offset;

        for (size_t output_x = 0; output_x < (size_t)r.n_w_head; output_x++) {
            args.filter_width = filter_w -
                ((args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) / args.dilation_w;
            int filter_width_excess = filter_w -
                (args.input_width + (args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) /
                    args.dilation_w;
            if (filter_width_excess > 0) {
                args.filter_width -= filter_width_excess;
            } else {
                filter_width_excess = 0;
            }

            input_x_real = conv_ptr_add(input_y_real,
                                        args.input_channel *
                                            ((args.stride_x * (int)output_x +
                                              (filter_w - args.filter_width - filter_width_excess) * args.dilation_w) -
                                             args.padding_w_head),
                                        feat_bytes);
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            args.filter_y_offset_unaligned = (filter_w - args.filter_width) * unaligned_filter_c_n_offset;
            args.xtensa_dilation_y_offset =
                (args.xtensa_dilation_y_offset_stable - args.input_channel -
                 (args.filter_width - 1) * args.dilation_w * args.input_channel_with_padding) *
                feat_bytes;
            args.filter_element = conv_ptr_add(
                filter_ptr_y, (filter_w - args.filter_width - filter_width_excess) * filter_c_n_ptr_offset, filt_bytes);
            args.filter_element_unaligned =
                conv_ptr_add(filter_ptr_y_unaligned,
                             (filter_w - args.filter_width - filter_width_excess) * args.filter_c,
                             filt_bytes);

            border(output_yx, input_x_real, (void *)&args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
        }

        input_x_real = conv_ptr_add(
            input_y_real, args.input_channel * (args.stride_x * r.n_w_head - args.padding_w_head), feat_bytes);
        args.filter_width = filter_w;
        args.xtensa_dilation_y_offset = (args.xtensa_dilation_y_offset_stable - args.input_channel -
                                         (args.filter_width - 1) * args.dilation_w * args.input_channel_with_padding) *
            feat_bytes;
        args.filter_y_offset = 0;
        args.filter_y_offset_unaligned = 0;
        args.filter_element = filter_ptr_y;
        args.filter_element_unaligned = filter_ptr_y_unaligned;
        for (size_t output_x = 0; output_x < (size_t)r.n_w_body; output_x++) {
            border(output_yx, input_x_real, (void *)&args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }

        for (size_t output_x = 0; output_x < (size_t)r.n_w_tail; output_x++) {
            args.filter_width = (args.padding_w_head + args.input_width -
                                 (r.n_w_head + r.n_w_body + (int)output_x) * args.stride_x + args.dilation_w - 1) /
                args.dilation_w;
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            args.filter_y_offset_unaligned = (filter_w - args.filter_width) * unaligned_filter_c_n_offset;
            args.xtensa_dilation_y_offset =
                (args.xtensa_dilation_y_offset_stable - args.input_channel -
                 (args.filter_width - 1) * args.dilation_w * args.input_channel_with_padding) *
                feat_bytes;
            border(output_yx, input_x_real, (void *)&args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }
    }

    args.filter_height = filter_h;
    input_y_real =
        conv_ptr_add(input_ptr, args.input_y_offset * ((args.stride_y * r.n_h_head) - args.padding_h_head), feat_bytes);
    filter_ptr_y = filter_ptr;
    filter_ptr_y_unaligned = filter_ptr_unaligned;
    args.filter_n_offset = 0;
    args.filter_n_offset_unaligned = 0;

    for (size_t output_y = 0; output_y < (size_t)r.n_h_body; output_y++) {
        for (size_t output_x = 0; output_x < (size_t)r.n_w_head; output_x++) {
            args.filter_width = filter_w -
                ((args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) / args.dilation_w;
            int filter_width_excess = filter_w -
                (args.input_width + (args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) /
                    args.dilation_w;
            if (filter_width_excess > 0) {
                args.filter_width -= filter_width_excess;
            } else {
                filter_width_excess = 0;
            }

            input_x_real = conv_ptr_add(input_y_real,
                                        args.input_channel *
                                            ((args.stride_x * (int)output_x +
                                              (filter_w - args.filter_width - filter_width_excess) * args.dilation_w) -
                                             args.padding_w_head),
                                        feat_bytes);
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            args.filter_y_offset_unaligned = (filter_w - args.filter_width) * unaligned_filter_c_n_offset;
            args.xtensa_dilation_y_offset =
                (args.xtensa_dilation_y_offset_stable - args.input_channel -
                 (args.filter_width - 1) * args.dilation_w * args.input_channel_with_padding) *
                feat_bytes;
            args.filter_element = conv_ptr_add(
                filter_ptr_y, (filter_w - args.filter_width - filter_width_excess) * filter_c_n_ptr_offset, filt_bytes);
            args.filter_element_unaligned =
                conv_ptr_add(filter_ptr_y_unaligned,
                             (filter_w - args.filter_width - filter_width_excess) * args.filter_c,
                             filt_bytes);
            border(output_yx, input_x_real, (void *)&args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
        }

        input_x_real = conv_ptr_add(
            input_y_real, args.input_channel * (args.stride_x * r.n_w_head - args.padding_w_head), feat_bytes);
        args.filter_width = filter_w;
        args.xtensa_dilation_y_offset = (args.xtensa_dilation_y_offset_stable - args.input_channel -
                                         (args.filter_width - 1) * args.dilation_w * args.input_channel_with_padding) *
            feat_bytes;
        args.filter_y_offset = 0;
        args.filter_y_offset_unaligned = 0;
        args.filter_element = filter_ptr_y;
        args.filter_element_unaligned = filter_ptr_y_unaligned;
        for (size_t output_x = 0; output_x < (size_t)r.n_w_body; output_x++) {
            body(output_yx, input_x_real, (void *)&args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }

        for (size_t output_x = 0; output_x < (size_t)r.n_w_tail; output_x++) {
            args.filter_width = (args.padding_w_head + args.input_width -
                                 (r.n_w_head + r.n_w_body + (int)output_x) * args.stride_x + args.dilation_w - 1) /
                args.dilation_w;
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            args.filter_y_offset_unaligned = (filter_w - args.filter_width) * unaligned_filter_c_n_offset;
            args.xtensa_dilation_y_offset =
                (args.xtensa_dilation_y_offset_stable - args.input_channel -
                 (args.filter_width - 1) * args.dilation_w * args.input_channel_with_padding) *
                feat_bytes;
            border(output_yx, input_x_real, (void *)&args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }
        input_y_real = conv_ptr_add(input_y_real, args.input_stride_y_offset, feat_bytes);
    }

    for (size_t output_y = 0; output_y < (size_t)r.n_h_tail; output_y++) {
        args.filter_height = (args.padding_h_head + args.input_height -
                              (r.n_h_head + r.n_h_body + (int)output_y) * args.stride_y + args.dilation_h - 1) /
            args.dilation_h;
        args.filter_n_offset = (filter_w * (filter_h - args.filter_height)) * filter_c_n_offset;
        args.filter_n_offset_unaligned = (filter_w * (filter_h - args.filter_height)) * unaligned_filter_c_n_offset;

        for (size_t output_x = 0; output_x < (size_t)r.n_w_head; output_x++) {
            args.filter_width = filter_w -
                ((args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) / args.dilation_w;
            int filter_width_excess = filter_w -
                (args.input_width + (args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) /
                    args.dilation_w;
            if (filter_width_excess > 0) {
                args.filter_width -= filter_width_excess;
            } else {
                filter_width_excess = 0;
            }

            input_x_real = conv_ptr_add(input_y_real,
                                        args.input_channel *
                                            ((args.stride_x * (int)output_x +
                                              (filter_w - args.filter_width - filter_width_excess) * args.dilation_w) -
                                             args.padding_w_head),
                                        feat_bytes);
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            args.filter_y_offset_unaligned = (filter_w - args.filter_width) * unaligned_filter_c_n_offset;
            args.xtensa_dilation_y_offset =
                (args.xtensa_dilation_y_offset_stable - args.input_channel -
                 (args.filter_width - 1) * args.dilation_w * args.input_channel_with_padding) *
                feat_bytes;
            args.filter_element = conv_ptr_add(
                filter_ptr_y, (filter_w - args.filter_width - filter_width_excess) * filter_c_n_ptr_offset, filt_bytes);
            args.filter_element_unaligned =
                conv_ptr_add(filter_ptr_y_unaligned,
                             (filter_w - args.filter_width - filter_width_excess) * args.filter_c,
                             filt_bytes);
            border(output_yx, input_x_real, (void *)&args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
        }

        input_x_real = conv_ptr_add(
            input_y_real, args.input_channel * (args.stride_x * r.n_w_head - args.padding_w_head), feat_bytes);
        args.filter_width = filter_w;
        args.filter_y_offset = 0;
        args.filter_y_offset_unaligned = 0;
        args.xtensa_dilation_y_offset = (args.xtensa_dilation_y_offset_stable - args.input_channel -
                                         (args.filter_width - 1) * args.dilation_w * args.input_channel_with_padding) *
            feat_bytes;
        args.filter_element = filter_ptr_y;
        args.filter_element_unaligned = filter_ptr_y_unaligned;
        for (size_t output_x = 0; output_x < (size_t)r.n_w_body; output_x++) {
            border(output_yx, input_x_real, (void *)&args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }

        for (size_t output_x = 0; output_x < (size_t)r.n_w_tail; output_x++) {
            args.filter_width = (args.padding_w_head + args.input_width -
                                 (r.n_w_head + r.n_w_body + (int)output_x) * args.stride_x + args.dilation_w - 1) /
                args.dilation_w;
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            args.filter_y_offset_unaligned = (filter_w - args.filter_width) * unaligned_filter_c_n_offset;
            args.xtensa_dilation_y_offset =
                (args.xtensa_dilation_y_offset_stable - args.input_channel -
                 (args.filter_width - 1) * args.dilation_w * args.input_channel_with_padding) *
                feat_bytes;
            border(output_yx, input_x_real, (void *)&args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }
        input_y_real = conv_ptr_add(input_y_real, args.input_stride_y_offset, feat_bytes);
    }
}

static void conv_loop_pie_map(ConvArgsType &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes, int filt_bytes)
{
    if (conv_is_1x1(args) || !conv_has_padding(args)) {
        void *input_ptr = args.input_element;
        void *output_ptr = args.output_element;
        int height = args.output_height;
        int width = args.output_width;
        if (conv_is_1x1(args) && conv_has_padding(args)) {
            ConvRegions r = conv_regions(args);
            void *zeros = tool::calloc_aligned(
                tool::get_aligned_size((size_t)args.input_channel * (size_t)feat_bytes), 1, MALLOC_CAP_DEFAULT);
            conv_each_1x1_pad(args, r, feat_bytes, [&](void *out) { body(out, zeros, (void *)&args); });
            heap_caps_free(zeros);
            conv_1x1_body_view(args, r, feat_bytes, &input_ptr, &output_ptr, &height, &width);
        }
        if (!conv_loop_pie_tiled(args, body, feat_bytes, filt_bytes, input_ptr, output_ptr, height, width)) {
            conv_loop_pie_body(args, body, feat_bytes, input_ptr, output_ptr, height, width);
        }
        return;
    }
    conv_loop_pie_grid(args, body, border, feat_bytes, filt_bytes);
}

extern "C" {
struct dl_cin16_body_t {
    void *acc;               /* 0  这一行中间段的累加器 */
    int n;                   /* 4 */
    const int8_t *in0;       /* 8  第一个点的窗口左上角，已经落到这 16 个输入通道 */
    int in_x_stride;         /* 12 下一个输出点，输入走多少字节 */
    const int8_t *filt;      /* 16 */
    int filt_tap_stride;     /* 20 */
    int step_x;              /* 24 抽头往右 */
    int step_y;              /* 28 一行抽头走完，补到下一行抽头 */
    int kh;                  /* 32 */
    int kw;                  /* 36 */
};
struct dl_cin16_tap_t {
    void *acc;             /* 0 */
    int n;                 /* 4 */
    const int8_t *in0;     /* 8 */
    int in_x_stride;       /* 12 */
    const int8_t *filt;    /* 16 这一个抽头、这一批 16 个输入通道 */
};
void dl_tie728_s8_acc_fill(void *acc, const void *bias, int n);
void dl_tie728_s8_tap_cin16(const dl_cin16_tap_t *tap);
void dl_tie728_s8_row_cin16(const dl_cin16_body_t *row);
void dl_tie728_s8_pix_cin16(void *acc, const int8_t **ins, const int8_t **fils, int ntaps);
void dl_tie728_s8_row_requant(int8_t *out, void *acc, int out_w, int mac_shift, int out_stride);
}

// 一行的 16 路累加器。优先放片内，这样换输入通道时不用把中间结果打到 PSRAM。
static void *conv_row_acc(int out_w)
{
    static portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;
    static void *buf[2] = {nullptr, nullptr};
    static int cap[2] = {0, 0};
    int core = (int)esp_cpu_get_core_id();
    if (core < 0 || core > 1) {
        core = 0;
    }
    portENTER_CRITICAL(&mux);
    void *slot = buf[core];
    int have = cap[core];
    portEXIT_CRITICAL(&mux);
    if (have >= out_w && slot != nullptr) {
        return slot;
    }
    void *fresh = heap_caps_aligned_alloc(16, (size_t)out_w * 64, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (fresh == nullptr) {
        fresh = heap_caps_aligned_alloc(16, (size_t)out_w * 64, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    }
    portENTER_CRITICAL(&mux);
    void *old = buf[core];
    buf[core] = fresh;
    cap[core] = fresh != nullptr ? out_w : 0;
    slot = buf[core];
    portEXIT_CRITICAL(&mux);
    if (old != nullptr && old != fresh) {
        heap_caps_free(old);
    }
    return slot;
}

// 核 1 只把下一批 16 个输入通道抄进片内。权重留在 Flash，核 0 计算时直接读。
struct CinPackJob {
    const int8_t *input0;
    int8_t *dst_in;
    int in_w;
    int in_h;
    int cin;
    int tile;
    int base_iy;
    int dil_h;
    int fh;
};

static CinPackJob g_pack_job;
static SemaphoreHandle_t g_pack_req;
static SemaphoreHandle_t g_pack_done;
static int8_t *g_ping_in[2];
static int g_ping_in_bytes;

static void pack_tile(const CinPackJob &job)
{
    for (int ty = 0; ty < job.fh; ++ty) {
        const int iy = job.base_iy + ty * job.dil_h;
        if ((unsigned)iy >= (unsigned)job.in_h) {
            continue;
        }
        const int8_t *src = job.input0 + iy * job.in_w * job.cin + job.tile * 16;
        int8_t *dst = job.dst_in + ty * job.in_w * 16;
        for (int x = 0; x < job.in_w; ++x) {
            memcpy(dst + x * 16, src + x * job.cin, 16);
        }
    }
}

static void cin_loader_task(void *)
{
    for (;;) {
        xSemaphoreTake(g_pack_req, portMAX_DELAY);
        pack_tile(g_pack_job);
        xSemaphoreGive(g_pack_done);
    }
}

static bool cin_ping_ready(int in_w, int fh)
{
    static bool ready = false;
    static bool tried = false;
    if (!tried) {
        tried = true;
        g_pack_req = xSemaphoreCreateBinary();
        g_pack_done = xSemaphoreCreateBinary();
        if (g_pack_req != nullptr && g_pack_done != nullptr &&
            xTaskCreatePinnedToCore(cin_loader_task, "cin_ld", 4096, nullptr, 5, nullptr, 1) == pdPASS) {
            ready = true;
        }
    }
    if (!ready) {
        return false;
    }
    const int in_bytes = fh * in_w * 16;
    if (g_ping_in[0] != nullptr && g_ping_in_bytes >= in_bytes) {
        return true;
    }
    for (int i = 0; i < 2; ++i) {
        heap_caps_free(g_ping_in[i]);
        g_ping_in[i] = nullptr;
    }
    g_ping_in_bytes = 0;
    for (int i = 0; i < 2; ++i) {
        g_ping_in[i] = static_cast<int8_t *>(
            heap_caps_aligned_alloc(16, (size_t)in_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        if (g_ping_in[i] == nullptr) {
            return false;
        }
    }
    g_ping_in_bytes = in_bytes;
    return true;
}

static void cin_issue_pack(const ConvArgsType &args,
                           const int8_t *input0,
                           int cin,
                           int tile,
                           int oy,
                           int slot)
{
    g_pack_job.input0 = input0;
    g_pack_job.dst_in = g_ping_in[slot];
    g_pack_job.in_w = args.input_width;
    g_pack_job.in_h = args.input_height;
    g_pack_job.cin = cin;
    g_pack_job.tile = tile;
    g_pack_job.base_iy = oy * args.stride_y - args.padding_h_head;
    g_pack_job.dil_h = args.dilation_h;
    g_pack_job.fh = args.filter_height;
    xSemaphoreGive(g_pack_req);
}

static void cin16_run_packed(void *acc, const ConvArgsType &args, int oy, int ow, int slot, const int8_t *filter_g, int cin, int tile)
{
    const int fh = args.filter_height;
    const int fw = args.filter_width;
    const int8_t *rows = g_ping_in[slot];
    for (int ty = 0; ty < fh; ++ty) {
        const int iy = oy * args.stride_y - args.padding_h_head + ty * args.dilation_h;
        if ((unsigned)iy >= (unsigned)args.input_height) {
            continue;
        }
        for (int tx = 0; tx < fw; ++tx) {
            const int need = args.padding_w_head - tx * args.dilation_w;
            int ox0 = need <= 0 ? 0 : (need + args.stride_x - 1) / args.stride_x;
            const int lim = args.input_width - 1 + args.padding_w_head - tx * args.dilation_w;
            int ox1 = lim < 0 ? 0 : lim / args.stride_x + 1;
            if (ox0 < 0) {
                ox0 = 0;
            }
            if (ox1 > ow) {
                ox1 = ow;
            }
            if (ox0 >= ox1) {
                continue;
            }
            const int ix = ox0 * args.stride_x - args.padding_w_head + tx * args.dilation_w;
            dl_cin16_tap_t tap = {};
            tap.acc = (uint8_t *)acc + ox0 * 64;
            tap.n = ox1 - ox0;
            tap.in0 = rows + (ty * args.input_width + ix) * 16;
            tap.in_x_stride = args.stride_x * 16;
            tap.filt = filter_g + (ty * fw + tx) * cin * 16 + tile * 256;
            dl_tie728_s8_tap_cin16(&tap);
        }
    }
}

// 输出通道仍是 16 个一组。组内先按输出的一行，再按 16 个输入通道把这一行的 3x3 做完。
// 一整张图的 int32 中间结果放不进缓存，所以按行切开；这一行对应的输入带只有十几 KB。
static bool conv_loop_pie_cin16(ConvArgsType &args)
{
    if (args.mac_shift < 0 || (args.activation_type != Linear && args.activation_type != ReLU)) {
        return false;
    }
    const int oh = args.output_height;
    const int ow = args.output_width;
    const int out_stride = args.output_x_offset;
    const int cin = args.input_channel;
    const int fh = args.filter_height;
    const int fw = args.filter_width;
    if (oh <= 0 || ow <= 0 || cin <= 0 || fh <= 0 || fw <= 0 || fh * fw > 16) {
        return false;
    }
    void *acc = conv_row_acc(ow);
    if (acc == nullptr || !cin_ping_ready(args.input_width, fh)) {
        return false;
    }

    const int groups = args.n_div_x;
    const int8_t *filter0 = (const int8_t *)args.filter_element;
    const int8_t *bias0 = (const int8_t *)args.bias_element;
    int8_t *output0 = (int8_t *)args.output_element;
    const int8_t *input0 = (const int8_t *)args.input_element;
    const int group_elems = fh * fw * cin * 16;
    const int cin_tiles = cin / 16;
    const bool relu = args.activation_type == ReLU;
    for (int g = 0; g < groups; ++g) {
        const int8_t *filter_g = filter0 + g * group_elems;
        const int8_t *bias_g = bias0 != nullptr ? bias0 + g * 64 : nullptr;
        int8_t *out_g = output0 + g * 16;
        for (int oy = 0; oy < oh; ++oy) {
            dl_tie728_s8_acc_fill(acc, bias_g, ow);
            cin_issue_pack(args, input0, cin, 0, oy, 0);
            xSemaphoreTake(g_pack_done, portMAX_DELAY);
            for (int tile = 0; tile < cin_tiles; ++tile) {
                const int slot = tile & 1;
                if (tile + 1 < cin_tiles) {
                    cin_issue_pack(args, input0, cin, tile + 1, oy, slot ^ 1);
                }
                cin16_run_packed(acc, args, oy, ow, slot, filter_g, cin, tile);
                if (tile + 1 < cin_tiles) {
                    xSemaphoreTake(g_pack_done, portMAX_DELAY);
                }
            }
            int8_t *out_row = out_g + oy * args.output_y_offset;
            dl_tie728_s8_row_requant(out_row, acc, ow, args.mac_shift, out_stride);
            if (relu) {
                for (int x = 0; x < ow; ++x) {
                    int8_t *p = out_row + x * out_stride;
                    for (int k = 0; k < 16; ++k) {
                        if (p[k] < 0) {
                            p[k] = 0;
                        }
                    }
                }
            }
        }
    }
    return true;
}

// 两个计算核各自发异步搬运。GDMA 搬整段输入，核不等待启动完成就回去算。
struct DmaSlot {
    SemaphoreHandle_t done;
    uint8_t *band[2];
    int bytes;
    int64_t issued_at;
    int pending;
};

static DmaSlot g_slot[2];
static uint8_t *g_wstage[2];
static int g_wstage_cap;
static int g_prepared;
alignas(16) static uint8_t g_scratch[136 * 1024];
static uint8_t *g_wheap;
static int g_wheap_cap;
static volatile int g_dma_state;
static int g_dma_used;
static int g_dma_skip;
static SemaphoreHandle_t g_hard_req;
static SemaphoreHandle_t g_hard_done;
static struct {
    const uint8_t *src;
    uint8_t *dst;
    size_t n;
} g_hard_job;

static void hard_reader(void *)
{
    for (;;) {
        xSemaphoreTake(g_hard_req, portMAX_DELAY);
        const int64_t t0 = esp_timer_get_time();
        if (g_hard_job.n > 0 && g_hard_job.dst != nullptr && g_hard_job.src != nullptr) {
            memcpy(g_hard_job.dst, g_hard_job.src, g_hard_job.n);
        }
        g_copy_us[1] += esp_timer_get_time() - t0;
        xSemaphoreGive(g_hard_done);
    }
}

static int dma_core(void)
{
    int core = (int)esp_cpu_get_core_id();
    if (core < 0 || core > 1) {
        core = 0;
    }
    return core;
}

static bool dma_row_ready(int core, int band_bytes)
{
    if (g_dma_state != 2 && g_dma_state != 3) {
        if (__sync_bool_compare_and_swap(&g_dma_state, 0, 1)) {
            g_hard_req = xSemaphoreCreateBinary();
            g_hard_done = xSemaphoreCreateBinary();
            const bool ok = g_hard_req != nullptr && g_hard_done != nullptr &&
                xTaskCreatePinnedToCore(hard_reader, "hard_read", 4096, nullptr, 5, nullptr, 1) == pdPASS;
            __sync_synchronize();
            g_dma_state = ok ? 2 : 3;
        } else {
            while (g_dma_state == 1) {
                vTaskDelay(1);
            }
        }
    }
    if (g_dma_state != 2) {
        return false;
    }
    DmaSlot &slot = g_slot[core];
    if (slot.band[0] != nullptr && slot.band[1] != nullptr && slot.bytes >= band_bytes) {
        return true;
    }
    for (int i = 0; i < 2; ++i) {
        heap_caps_free(slot.band[i]);
        slot.band[i] = static_cast<uint8_t *>(
            heap_caps_aligned_alloc(16, (size_t)band_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        if (slot.band[i] == nullptr) {
            return false;
        }
    }
    slot.bytes = band_bytes;
    return true;
}

static void dma_row_span(const ConvArgsType &args, int oy, int *y_copy, int *ncopy, int *local_pad)
{
    const int span = (args.filter_height - 1) * args.dilation_h + 1;
    const int y0 = oy * args.stride_y - args.padding_h_head;
    const int yc = y0 < 0 ? 0 : y0;
    int y_end = y0 + span;
    if (y_end > args.input_height) {
        y_end = args.input_height;
    }
    *y_copy = yc;
    *ncopy = y_end - yc;
    *local_pad = yc - y0;
}

static bool dma_row_view_ok(const ConvArgsType &args)
{
    if (args.dilation_h != 1 || args.dilation_w != 1 || args.filter_height <= 0 || args.input_width <= 0 ||
        args.input_channel <= 0 || args.output_height <= 0) {
        return false;
    }
    if (conv_is_1x1(args)) {
        return !conv_has_padding(args);
    }
    const ConvRegions full = conv_regions(args);
    for (int oy = 0; oy < args.output_height; ++oy) {
        int y_copy = 0;
        int ncopy = 0;
        int local_pad = 0;
        dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
        if (ncopy <= 0) {
            return false;
        }
        ConvArgsType view = args;
        view.input_height = ncopy;
        view.padding_h_head = local_pad;
        view.padding_h_tail = 0;
        view.output_height = 1;
        const ConvRegions vr = conv_regions(view);
        const int cls = oy < full.n_h_head ? 0 : oy < full.n_h_head + full.n_h_body ? 1 : 2;
        const bool ok = (cls == 0 && vr.n_h_head == 1 && vr.n_h_body == 0 && vr.n_h_tail == 0) ||
            (cls == 1 && vr.n_h_head == 0 && vr.n_h_body == 1 && vr.n_h_tail == 0) ||
            (cls == 2 && vr.n_h_head == 0 && vr.n_h_body == 0 && vr.n_h_tail == 1);
        if (!ok) {
            return false;
        }
    }
    return true;
}

// 核 1 同步 memcpy 整段。计算核发出去就继续算上一块，不再走 GDMA。
static bool dma_kick(int, const uint8_t *src, uint8_t *dst, size_t n)
{
    if (dst == nullptr || n == 0 || g_hard_req == nullptr) {
        return false;
    }
    g_hard_job.src = src;
    g_hard_job.dst = dst;
    g_hard_job.n = n;
    xSemaphoreGive(g_hard_req);
    return true;
}

static void dma_wait(int core)
{
    DmaSlot &slot = g_slot[core];
    const int pending = slot.pending;
    if (pending <= 0) {
        return;
    }
    slot.pending = 0;
    const int64_t tw = esp_timer_get_time();
    for (int i = 0; i < pending; ++i) {
        xSemaphoreTake(g_hard_done, portMAX_DELAY);
    }
    g_wait_us[core] += esp_timer_get_time() - tw;
}

static bool dma_issue_row(int core, const ConvArgsType &args, const uint8_t *input0, int oy, int slot)
{
    int y_copy = 0;
    int ncopy = 0;
    int local_pad = 0;
    dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
    const uint8_t *src = input0 + (size_t)y_copy * (size_t)args.input_width * (size_t)args.input_channel;
    const size_t n = (size_t)ncopy * (size_t)args.input_width * (size_t)args.input_channel;
    DmaSlot &band = g_slot[core];
    band.issued_at = esp_timer_get_time();
    band.pending = dma_kick(core, src, band.band[slot], n) ? 1 : 0;
    if (band.pending == 0 && n > 0 && band.band[slot] != nullptr) {
        memcpy(band.band[slot], src, n);
    }
    return band.pending > 0;
}

static void dma_compute_group_row(const ConvArgsType &group,
                                  conv_pie_fn_t body,
                                  conv_pie_fn_t border,
                                  int feat_bytes,
                                  int oy,
                                  uint8_t *band)
{
    int y_copy = 0;
    int ncopy = 0;
    int local_pad = 0;
    dma_row_span(group, oy, &y_copy, &ncopy, &local_pad);
    ConvArgsType view = group;
    view.input_element = band;
    view.input_height = ncopy;
    view.padding_h_head = local_pad;
    view.padding_h_tail = 0;
    view.output_height = 1;
    view.output_element = conv_ptr_add(group.output_element, oy * group.output_y_offset, feat_bytes);
    conv_loop_pie_map(view, body, border, feat_bytes, 1);
}

static SemaphoreHandle_t g_dma_sem;
static async_memcpy_handle_t g_mcp;

static bool IRAM_ATTR dma_done_cb(async_memcpy_handle_t, async_memcpy_event_t *, void *)
{
    BaseType_t hp = pdFALSE;
    xSemaphoreGiveFromISR(g_dma_sem, &hp);
    return hp == pdTRUE;
}

static bool dma_memcpy_ready(void)
{
    if (g_mcp != nullptr) {
        return true;
    }
    if (g_dma_sem == nullptr) {
        g_dma_sem = xSemaphoreCreateBinary();
    }
    async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();
    cfg.backlog = 4;
    cfg.dma_burst_size = 16;
    if (g_dma_sem == nullptr || esp_async_memcpy_install(&cfg, &g_mcp) != ESP_OK) {
        g_mcp = nullptr;
        return false;
    }
    return true;
}

// 核 1：要么按缓存行摸下一截输入，要么把下一组权重抄进片内。核 0 不等。
static TaskHandle_t g_pref_task;
static volatile int g_pref_seq;
static volatile int g_pref_done;
static int g_pref_op;
static uint8_t *g_pref_dst;
static const uint8_t *g_pref_ptr;
static size_t g_pref_n;

static void pref_touch(const uint8_t *p, size_t n)
{
    if (p == nullptr || n == 0) {
        return;
    }
    const int64_t t0 = esp_timer_get_time();
    uint32_t sink = 0;
    const uint8_t *end = p + n;
    for (; p < end; p += 64) {
        sink += *p;
    }
    asm volatile("" ::"r"(sink));
    g_copy_us[1] += esp_timer_get_time() - t0;
}

static void pref_copy(uint8_t *dst, const uint8_t *src, size_t n)
{
    if (dst == nullptr || src == nullptr || n == 0) {
        return;
    }
    const int64_t t0 = esp_timer_get_time();
    memcpy(dst, src, n);
    g_copy_us[1] += esp_timer_get_time() - t0;
}

static void pref_task(void *)
{
    int finished = 0;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        for (;;) {
            const int seq = g_pref_seq;
            if (seq == finished) {
                break;
            }
            const int op = g_pref_op;
            uint8_t *dst = g_pref_dst;
            const uint8_t *p = g_pref_ptr;
            const size_t n = g_pref_n;
            __sync_synchronize();
            if (g_pref_seq != seq) {
                continue;
            }
            if (op == 1) {
                pref_copy(dst, p, n);
            } else {
                pref_touch(p, n);
            }
            finished = seq;
            __sync_synchronize();
            g_pref_done = seq;
        }
    }
}

// 返回这次的序号。任务没起来时返回 0，调用方自己搬。
static int pref_kick_op(int op, uint8_t *dst, const uint8_t *src, size_t n)
{
    if (n == 0 || src == nullptr) {
        return 0;
    }
    if (g_pref_task == nullptr &&
        xTaskCreatePinnedToCore(pref_task, "pref", 4096, nullptr, 5, &g_pref_task, 1) != pdPASS) {
        g_pref_task = nullptr;
        return 0;
    }
    g_pref_op = op;
    g_pref_dst = dst;
    g_pref_ptr = src;
    g_pref_n = n;
    __sync_synchronize();
    const int seq = g_pref_seq + 1;
    g_pref_seq = seq;
    xTaskNotifyGive(g_pref_task);
    return seq;
}

static void pref_wait_seq(int seq)
{
    if (seq <= 0) {
        return;
    }
    const int64_t t0 = esp_timer_get_time();
    while (g_pref_done < seq) {
    }
    g_wait_us[0] += esp_timer_get_time() - t0;
}

// 只预热下一行窗口里、当前行还没覆盖到的输入行。max_n>0 时最多摸这么多字节，避免在同一组里再叠一行。
static void pref_new_rows(const ConvArgsType &args, const uint8_t *input0, int oy_cur, int oy_next, size_t max_n)
{
    int y_next = 0;
    int n_next = 0;
    int pad_next = 0;
    dma_row_span(args, oy_next, &y_next, &n_next, &pad_next);
    int y0 = y_next;
    int nrows = n_next;
    if (oy_cur >= 0) {
        int y_cur = 0;
        int n_cur = 0;
        int pad_cur = 0;
        dma_row_span(args, oy_cur, &y_cur, &n_cur, &pad_cur);
        const int cur_end = y_cur + n_cur;
        const int next_end = y_next + n_next;
        y0 = y_next > cur_end ? y_next : cur_end;
        nrows = next_end - y0;
    }
    if (nrows <= 0 || y0 < 0) {
        return;
    }
    const int row_b = args.input_width * args.input_channel;
    const uint8_t *src = input0 + (size_t)y0 * (size_t)row_b;
    size_t bytes = (size_t)nrows * (size_t)row_b;
    if (max_n > 0 && bytes > max_n) {
        bytes = max_n;
    }
    pref_kick_op(0, nullptr, src, bytes);
}

static void compute_psram_row(const ConvArgsType &group,
                              conv_pie_fn_t body,
                              conv_pie_fn_t border,
                              int feat_bytes,
                              int oy,
                              const uint8_t *input0)
{
    int y_copy = 0;
    int ncopy = 0;
    int local_pad = 0;
    dma_row_span(group, oy, &y_copy, &ncopy, &local_pad);
    ConvArgsType view = group;
    view.input_element = const_cast<uint8_t *>(input0 + (size_t)y_copy * (size_t)group.input_width * (size_t)group.input_channel);
    view.input_height = ncopy;
    view.padding_h_head = local_pad;
    view.padding_h_tail = 0;
    view.output_height = 1;
    view.output_element = conv_ptr_add(group.output_element, oy * group.output_y_offset, feat_bytes);
    conv_loop_pie_map(view, body, border, feat_bytes, 1);
}

static void dma_strip_range(const ConvArgsType &args, int oy0, int oy1, int *y0_out, int *n_out)
{
    const int span = (args.filter_height - 1) * args.dilation_h + 1;
    int y0 = oy0 * args.stride_y - args.padding_h_head;
    int y1 = (oy1 - 1) * args.stride_y - args.padding_h_head + span;
    if (y0 < 0) {
        y0 = 0;
    }
    if (y1 > args.input_height) {
        y1 = args.input_height;
    }
    if (y1 < y0) {
        y1 = y0;
    }
    *y0_out = y0;
    *n_out = y1 - y0;
}

static bool dma_issue_strip(int core, const uint8_t *input0, int y0, int nrows, int row_b, int slot)
{
    const uint8_t *src = input0 + (size_t)y0 * (size_t)row_b;
    const size_t n = (size_t)nrows * (size_t)row_b;
    DmaSlot &band = g_slot[core];
    band.issued_at = esp_timer_get_time();
    band.pending = dma_kick(core, src, band.band[slot], n) ? 1 : 0;
    if (band.pending == 0 && n > 0 && band.band[slot] != nullptr) {
        const int64_t t0 = esp_timer_get_time();
        memcpy(band.band[slot], src, n);
        g_copy_us[core] += esp_timer_get_time() - t0;
    }
    return true;
}

// 一段输入只搬一次。这段里 16 组输出都从片内读，权重也先放进片内。下一段由另一个核在计算时搬好。
static bool conv_loop_pie_dma(ConvArgsType &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes, int filt_bytes)
{
    if (g_skip_dma) {
        return false;
    }
    if (feat_bytes != 1 || !dma_row_view_ok(args)) {
        g_dma_skip++;
        return false;
    }
    const int core = dma_core();
    const int row_b = args.input_width * args.input_channel;
    const int oh = args.output_height;
    if (row_b <= 0 || oh <= 0) {
        g_dma_skip++;
        return false;
    }
    const int band_bytes = args.filter_height * args.input_width * args.input_channel;
    if (band_bytes <= 0 || band_bytes > 32 * 1024) {
        g_dma_skip++;
        return false;
    }
    if (!g_prepared) {
        if (!dma_row_ready(core, 256)) {
            g_dma_skip++;
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            heap_caps_free(g_slot[core].band[i]);
            g_slot[core].band[i] = nullptr;
        }
        g_heap_kb = (int)(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) / 1024);
        g_prepared = 1;
    }
    g_slot[core].band[0] = g_scratch + 72 * 1024;
    g_slot[core].band[1] = g_scratch + 104 * 1024;
    g_slot[core].bytes = 32 * 1024;
    if (row_b > g_strip_rowb) {
        g_strip_rowb = row_b;
        g_strip_h = oh;
        g_strip_kb = band_bytes / 1024;
        g_strip_ping = 1;
    }
    g_dma_used++;
    const int lanes = 16 / feat_bytes;
    const int groups = args.n_div_x;
    const int group_elems = args.filter_height * args.filter_width * args.filter_c * lanes;
    const void *filter0 = args.filter_element;
    const void *filter_u0 = args.filter_element_unaligned;
    const void *bias0 = args.bias_element;
    void *factor0 = args.tie_filter_channel_factor;
    void *output0 = args.output_element;
    const uint8_t *input0 = static_cast<const uint8_t *>(args.input_element);
    const bool per_channel = args.mac_shift < 0;
    const int bias_bytes = (int)sizeof(int32_t);

    uint8_t *wbuf[2] = {g_scratch, g_scratch + 36 * 1024};
    int weight_ready = -1;
    for (int g = 0; g < groups; ++g) {
        ConvArgsType group = args;
        group.n_div_x = 1;
        group.output_channel = lanes;
        group.filter_element = conv_ptr_add(filter0, g * group_elems, filt_bytes);
        group.filter_element_unaligned = conv_ptr_add(filter_u0, g * group_elems, filt_bytes);
        if (bias0 != nullptr) {
            group.bias_element = conv_ptr_add(bias0, g * lanes, bias_bytes);
        }
        if (per_channel && factor0 != nullptr) {
            group.tie_filter_channel_factor = conv_ptr_add(factor0, g * lanes, feat_bytes);
        }
        group.output_element = conv_ptr_add(output0, g * lanes, feat_bytes);
        const int nbytes = group_elems * filt_bytes;
        const int wb = g & 1;
        if (weight_ready == wb) {
            dma_wait(core);
            weight_ready = -1;
            group.filter_element = wbuf[wb];
            group.filter_element_unaligned = wbuf[wb];
        } else if (nbytes > 0 && nbytes <= 36 * 1024) {
            const int64_t tw = esp_timer_get_time();
            memcpy(wbuf[wb], group.filter_element, (size_t)nbytes);
            g_copy_us[core] += esp_timer_get_time() - tw;
            group.filter_element = wbuf[wb];
            group.filter_element_unaligned = wbuf[wb];
        }
        dma_issue_row(core, args, input0, 0, 0);
        dma_wait(core);
        for (int oy = 0; oy < oh; ++oy) {
            const int slot = oy & 1;
            if (oy + 1 < oh) {
                dma_issue_row(core, args, input0, oy + 1, slot ^ 1);
            } else if (g + 1 < groups && nbytes > 0 && nbytes <= 36 * 1024) {
                const void *next = conv_ptr_add(filter0, (g + 1) * group_elems, filt_bytes);
                if (dma_kick(core, static_cast<const uint8_t *>(next), wbuf[wb ^ 1], (size_t)nbytes)) {
                    g_slot[core].pending = 1;
                    weight_ready = wb ^ 1;
                }
            }
            int64_t tc = esp_timer_get_time();
            dma_compute_group_row(group, body, border, feat_bytes, oy, g_slot[core].band[slot]);
            g_comp_us[core] += esp_timer_get_time() - tc;
            if (oy + 1 < oh || weight_ready == (wb ^ 1)) {
                dma_wait(core);
                if (weight_ready == (wb ^ 1) && oy + 1 >= oh) {
                    weight_ready = wb ^ 1;
                } else if (oy + 1 < oh) {
                    weight_ready = -1;
                }
            }
        }
    }
    return true;
}

// 这一层还在用的输入行放进片内空位。整图放得下就只搬一次；放不下就留一个窗口，滑到下一行时只补新行。
// 层函数返回后不再留这个输入指针，张量该释放还是由模型释放。
static bool conv_loop_pie_slot(ConvArgsType &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes, int filt_bytes)
{
    const int lanes = 16 / feat_bytes;
    const int groups = args.n_div_x;
    const int group_elems = args.filter_height * args.filter_width * args.filter_c * lanes;
    const int nbytes = group_elems * filt_bytes;
    const int row_b = args.input_width * args.input_channel;
    const int slot_cap = 40 * 1024;
    // 只固定大核。小层的权重组不到 16KB，按行重搬会让核 0 干等。
    if (nbytes < 16 * 1024 || nbytes > 48 * 1024 || row_b <= 0 || groups <= 0 || args.output_height <= 0) {
        return false;
    }
    int max_n = 0;
    for (int oy = 0; oy < args.output_height; ++oy) {
        int y_copy = 0;
        int ncopy = 0;
        int local_pad = 0;
        dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
        if (ncopy > max_n) {
            max_n = ncopy;
        }
    }
    const size_t win_n = (size_t)max_n * (size_t)row_b;
    const size_t map_n = (size_t)args.input_height * (size_t)row_b;
    if (win_n == 0 || win_n > (size_t)slot_cap) {
        return false;
    }
    uint8_t *wb0 = g_scratch;
    uint8_t *wb1 = g_scratch + 48 * 1024;
    uint8_t *slot = g_scratch + 96 * 1024;
    const uint8_t *input0 = static_cast<const uint8_t *>(args.input_element);
    const void *filter0 = args.filter_element;
    const void *bias0 = args.bias_element;
    void *factor0 = args.tie_filter_channel_factor;
    void *output0 = args.output_element;
    const bool per_channel = args.mac_shift < 0;
    const int bias_bytes = (int)sizeof(int32_t);
    const bool full = map_n > 0 && map_n <= (size_t)slot_cap;

    auto stage_local = [](uint8_t *dst, const void *src, int n) {
        const int64_t t0 = esp_timer_get_time();
        memcpy(dst, src, (size_t)n);
        g_copy_us[0] += esp_timer_get_time() - t0;
    };
    if (full) {
        stage_local(slot, input0, (int)map_n);
        g_slot_full++;
        for (int g = 0; g < groups; ++g) {
            ConvArgsType group = args;
            group.n_div_x = 1;
            group.output_channel = lanes;
            const void *src = conv_ptr_add(filter0, g * group_elems, filt_bytes);
            stage_local(wb0, src, nbytes);
            group.filter_element = wb0;
            group.filter_element_unaligned = wb0;
            if (bias0 != nullptr) {
                group.bias_element = conv_ptr_add(bias0, g * lanes, bias_bytes);
            }
            if (per_channel && factor0 != nullptr) {
                group.tie_filter_channel_factor = conv_ptr_add(factor0, g * lanes, feat_bytes);
            }
            group.output_element = conv_ptr_add(output0, g * lanes, feat_bytes);
            for (int oy = 0; oy < args.output_height; ++oy) {
                const int64_t tf = esp_timer_get_time();
                compute_psram_row(group, body, border, feat_bytes, oy, slot);
                g_fall_us[0] += esp_timer_get_time() - tf;
            }
        }
        return true;
    }

    g_slot_win++;
    uint8_t *wps = nullptr;
    const size_t all_w = (size_t)groups * (size_t)nbytes;
    if (all_w <= 1536 * 1024) {
        wps = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, all_w, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    }
    if (wps == nullptr) {
        g_slot_win--;
        return false;
    }
    stage_local(wps, filter0, (int)all_w);
    filter0 = wps;
    stage_local(wb0, filter0, nbytes);
    int have_y = -1;
    int have_n = 0;
    int inflight = 0;
    int inflight_buf = -1;
    for (int oy = 0; oy < args.output_height; ++oy) {
        int y_copy = 0;
        int ncopy = 0;
        int local_pad = 0;
        dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
        if (have_y == y_copy && have_n == ncopy) {
        } else if (have_y >= 0 && y_copy > have_y && y_copy < have_y + have_n &&
                   (have_y + have_n - y_copy) <= ncopy) {
            const int keep = have_y + have_n - y_copy;
            const int64_t t0 = esp_timer_get_time();
            memmove(slot, slot + (size_t)(y_copy - have_y) * (size_t)row_b, (size_t)keep * (size_t)row_b);
            const int add = ncopy - keep;
            if (add > 0) {
                memcpy(slot + (size_t)keep * (size_t)row_b,
                       input0 + (size_t)(have_y + have_n) * (size_t)row_b, (size_t)add * (size_t)row_b);
            }
            g_copy_us[0] += esp_timer_get_time() - t0;
            have_y = y_copy;
            have_n = ncopy;
        } else {
            stage_local(slot, input0 + (size_t)y_copy * (size_t)row_b, ncopy * row_b);
            have_y = y_copy;
            have_n = ncopy;
        }
        (void)local_pad;
        for (int g = 0; g < groups; ++g) {
            const int buf = g & 1;
            if (inflight_buf == buf) {
                pref_wait_seq(inflight);
                inflight = 0;
                inflight_buf = -1;
            }
            uint8_t *wb = buf == 0 ? wb0 : wb1;
            ConvArgsType group = args;
            group.n_div_x = 1;
            group.output_channel = lanes;
            group.filter_element = wb;
            group.filter_element_unaligned = wb;
            if (bias0 != nullptr) {
                group.bias_element = conv_ptr_add(bias0, g * lanes, bias_bytes);
            }
            if (per_channel && factor0 != nullptr) {
                group.tie_filter_channel_factor = conv_ptr_add(factor0, g * lanes, feat_bytes);
            }
            group.output_element = conv_ptr_add(output0, g * lanes, feat_bytes);
            const bool more = g + 1 < groups || oy + 1 < args.output_height;
            const int next_buf = g + 1 < groups ? (buf ^ 1) : 0;
            const void *next = more ? conv_ptr_add(filter0, (g + 1 < groups ? g + 1 : 0) * group_elems, filt_bytes) : nullptr;
            uint8_t *next_wb = next_buf == 0 ? wb0 : wb1;
            if (more && next_buf != buf) {
                inflight = pref_kick_op(1, next_wb, static_cast<const uint8_t *>(next), (size_t)nbytes);
                if (inflight == 0) {
                    stage_local(next_wb, next, nbytes);
                }
                inflight_buf = next_buf;
            }
            const int64_t tf = esp_timer_get_time();
            dma_compute_group_row(group, body, border, feat_bytes, oy, slot);
            g_fall_us[0] += esp_timer_get_time() - tf;
            if (more && next_buf == buf) {
                stage_local(next_wb, next, nbytes);
                inflight = 0;
                inflight_buf = -1;
            }
        }
    }
    if (inflight_buf >= 0) {
        pref_wait_seq(inflight);
    }
    heap_caps_free(wps);
    return true;
}

static void copy_add(uint8_t *dst, const void *src, size_t n)
{
    if (dst == nullptr || src == nullptr || n == 0) {
        return;
    }
    const int64_t t0 = esp_timer_get_time();
    memcpy(dst, src, n);
    g_copy_us[0] += esp_timer_get_time() - t0;
}

static void stage_filter_heap(ConvArgsType &args, int nbytes)
{
    if (nbytes <= 0 || nbytes > 48 * 1024) {
        return;
    }
    if (g_wheap_cap < nbytes) {
        if (dma_core() == 0) {
            heap_caps_free(g_wheap);
            g_wheap = static_cast<uint8_t *>(
                heap_caps_aligned_alloc(16, (size_t)nbytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
            g_wheap_cap = g_wheap != nullptr ? nbytes : 0;
        } else {
            while (g_wheap_cap < nbytes) {
            }
        }
    }
    const void *src = args.filter_element;
    if (g_wheap != nullptr && dma_core() == 0) {
        memcpy(g_wheap, src, (size_t)nbytes);
    } else if (g_wheap != nullptr) {
        return;
    }
    if (g_wheap != nullptr) {
        args.filter_element = g_wheap;
        args.filter_element_unaligned = g_wheap;
    }
}

static volatile int g_exp_dma_done;
static int g_exp_dma_on;

static bool IRAM_ATTR exp_dma_cb(async_memcpy_handle_t, async_memcpy_event_t *, void *)
{
    g_exp_dma_done = 1;
    return false;
}

static void exp_dma_wait(void)
{
    if (!g_exp_dma_on) {
        return;
    }
    const int64_t t0 = esp_timer_get_time();
    const int64_t lim = t0 + 300000;
    while (!g_exp_dma_done && esp_timer_get_time() < lim) {
    }
    g_wait_us[0] += esp_timer_get_time() - t0;
    g_exp_dma_on = 0;
}

// 返回 2：DMA 已发出。返回 1：已经同步抄完。
static int exp_dma_start(uint8_t *dst, const uint8_t *src, size_t n)
{
    if (n == 0) {
        return 1;
    }
    if (((uintptr_t)dst % 16) == 0 && ((uintptr_t)src % 16) == 0 && (n % 16) == 0 && dma_memcpy_ready()) {
        g_exp_dma_done = 0;
        g_exp_dma_on = 1;
        if (esp_async_memcpy(g_mcp, dst, const_cast<uint8_t *>(src), n, exp_dma_cb, nullptr) == ESP_OK) {
            return 2;
        }
        g_exp_dma_on = 0;
    }
    copy_add(dst, src, n);
    return 1;
}

static int pref_wait_limit(int seq, int ms)
{
    if (seq <= 0) {
        return 1;
    }
    const int64_t t0 = esp_timer_get_time();
    const int64_t lim = t0 + (int64_t)ms * 1000;
    while (g_pref_done < seq) {
        if (esp_timer_get_time() > lim) {
            g_wait_us[0] += esp_timer_get_time() - t0;
            return 0;
        }
    }
    g_wait_us[0] += esp_timer_get_time() - t0;
    return 1;
}

static int g_wseq;
static int g_w_on_heap;
static const uint8_t *g_keep_in;
static int g_keep_bytes;

struct ExpHold {
    const uint8_t *base;
    uint8_t *slot;
    int y;
    int n;
    int rb;
    int cap;
    int dma_rows;
};
static ExpHold g_hold;

static void exp_quiesce(void)
{
    exp_dma_wait();
    g_hold.dma_rows = 0;
}

static void exp_reset_layer_state(void)
{
    exp_quiesce();
    g_hold.base = nullptr;
    g_hold.slot = nullptr;
    g_hold.y = 0;
    g_hold.n = 0;
    g_hold.rb = 0;
    g_hold.cap = 0;
    g_wseq = 0;
    g_keep_in = nullptr;
    g_keep_bytes = 0;
}

static void hold_init(uint8_t *slot, int cap_bytes, int rb, const uint8_t *base)
{
    if (g_hold.base == base && g_hold.rb == rb && g_hold.slot == slot && g_hold.cap > 0) {
        return;
    }
    exp_dma_wait();
    g_hold.dma_rows = 0;
    g_hold.base = base;
    g_hold.slot = slot;
    g_hold.y = 0;
    g_hold.n = 0;
    g_hold.rb = rb;
    g_hold.cap = rb > 0 ? cap_bytes / rb : 0;
}

static void hold_finish_dma(void)
{
    if (g_hold.dma_rows == 0 && !g_exp_dma_on) {
        return;
    }
    exp_dma_wait();
    g_hold.n += g_hold.dma_rows;
    g_hold.dma_rows = 0;
}

static uint8_t *hold_window(const uint8_t *input0, int y, int n)
{
    hold_finish_dma();
    if (g_hold.cap <= 0 || g_hold.slot == nullptr || g_hold.rb <= 0) {
        return nullptr;
    }
    if (n > g_hold.cap) {
        n = g_hold.cap;
    }
    if (g_hold.n > 0 && y > g_hold.y) {
        int drop = y - g_hold.y;
        if (drop > g_hold.n) {
            drop = g_hold.n;
        }
        const int keep = g_hold.n - drop;
        if (drop > 0 && keep > 0) {
            memmove(g_hold.slot, g_hold.slot + (size_t)drop * g_hold.rb, (size_t)keep * g_hold.rb);
        }
        g_hold.y += drop;
        g_hold.n = keep;
    }
    if (y < g_hold.y || g_hold.n == 0) {
        g_hold.y = y;
        g_hold.n = 0;
    }
    int have_end = g_hold.y + g_hold.n;
    const int need_end = y + n;
    if (need_end > have_end) {
        int add = need_end - have_end;
        int room = g_hold.cap - g_hold.n;
        if (add > room) {
            int can = y - g_hold.y;
            if (can < 0) {
                can = 0;
            }
            if (can > g_hold.n) {
                can = g_hold.n;
            }
            int drop = add - room;
            if (drop > can) {
                drop = can;
            }
            if (drop > 0) {
                const int keep = g_hold.n - drop;
                if (keep > 0) {
                    memmove(g_hold.slot, g_hold.slot + (size_t)drop * g_hold.rb, (size_t)keep * g_hold.rb);
                }
                g_hold.y += drop;
                g_hold.n = keep;
                have_end = g_hold.y + g_hold.n;
            }
            add = need_end - (g_hold.y + g_hold.n);
            room = g_hold.cap - g_hold.n;
            if (add > room) {
                add = room;
            }
        }
        if (add > 0) {
            copy_add(g_hold.slot + (size_t)g_hold.n * g_hold.rb, input0 + (size_t)have_end * g_hold.rb,
                     (size_t)add * g_hold.rb);
            g_hold.n += add;
        }
    }
    if (y < g_hold.y || y >= g_hold.y + g_hold.n) {
        return nullptr;
    }
    return g_hold.slot + (size_t)(y - g_hold.y) * g_hold.rb;
}

static void hold_arm_next(const uint8_t *input0, int y, int n)
{
    if (g_hold.dma_rows != 0 || g_exp_dma_on || g_hold.cap <= 0 || g_hold.rb <= 0) {
        return;
    }
    if (y < g_hold.y) {
        return;
    }
    const int need_end = y + n;
    const int have_end = g_hold.y + g_hold.n;
    if (need_end <= have_end) {
        return;
    }
    int add = need_end - have_end;
    const int room = g_hold.cap - g_hold.n;
    if (add > room) {
        add = room;
    }
    if (add <= 0) {
        return;
    }
    const uint8_t *src = input0 + (size_t)have_end * g_hold.rb;
    uint8_t *dst = g_hold.slot + (size_t)g_hold.n * g_hold.rb;
    const int rc = exp_dma_start(dst, src, (size_t)add * g_hold.rb);
    if (rc == 2) {
        g_hold.dma_rows = add;
    } else if (rc == 1) {
        g_hold.n += add;
    }
}

static void pref_half_new(const ConvArgsType &args, const uint8_t *input0, int oy_cur, int oy_next)
{
    int y_next = 0;
    int n_next = 0;
    int pad_next = 0;
    dma_row_span(args, oy_next, &y_next, &n_next, &pad_next);
    int y0 = y_next;
    int nrows = n_next;
    if (oy_cur >= 0) {
        int y_cur = 0;
        int n_cur = 0;
        int pad_cur = 0;
        dma_row_span(args, oy_cur, &y_cur, &n_cur, &pad_cur);
        const int cur_end = y_cur + n_cur;
        const int next_end = y_next + n_next;
        y0 = y_next > cur_end ? y_next : cur_end;
        nrows = next_end - y0;
    }
    if (nrows <= 0 || y0 < 0) {
        return;
    }
    const int row_b = args.input_width * args.input_channel;
    const size_t bytes = (size_t)nrows * (size_t)row_b;
    const size_t half = bytes / 2;
    if (half == 0) {
        return;
    }
    const uint8_t *src = input0 + (size_t)y0 * (size_t)row_b + (bytes - half);
    pref_kick_op(0, nullptr, src, half);
}

static bool pref_idle(void)
{
    return g_wseq == 0 || g_pref_done >= g_wseq;
}

static void wpre_begin(ConvArgsType &args, const void *filter0, int g, int groups, int group_elems, int filt_bytes,
                       int nbytes)
{
    uint8_t *tail = g_scratch + 100 * 1024;
    if (g == 0) {
        args.filter_element = conv_ptr_add(filter0, 0, filt_bytes);
        args.filter_element_unaligned = args.filter_element;
        stage_filter_heap(args, nbytes);
        g_w_on_heap = 1;
        g_wseq = 0;
        if (g + 1 < groups && tail != nullptr) {
            const void *next = conv_ptr_add(filter0, group_elems, filt_bytes);
            g_wseq = pref_kick_op(1, tail, static_cast<const uint8_t *>(next), (size_t)nbytes);
            if (g_wseq == 0) {
                copy_add(tail, next, (size_t)nbytes);
            }
        }
        return;
    }
    if (g_wseq != 0 && !pref_wait_limit(g_wseq, 200)) {
        const void *need = conv_ptr_add(filter0, g * group_elems, filt_bytes);
        if (g_w_on_heap) {
            copy_add(tail, need, (size_t)nbytes);
        } else if (g_wheap != nullptr) {
            copy_add(g_wheap, need, (size_t)nbytes);
        }
    }
    g_wseq = 0;
    if (g_w_on_heap) {
        args.filter_element = tail;
        args.filter_element_unaligned = tail;
        g_w_on_heap = 0;
    } else {
        args.filter_element = g_wheap;
        args.filter_element_unaligned = g_wheap;
        g_w_on_heap = 1;
    }
    if (g + 1 < groups) {
        const void *next = conv_ptr_add(filter0, (g + 1) * group_elems, filt_bytes);
        uint8_t *dst = g_w_on_heap ? tail : g_wheap;
        if (dst != nullptr) {
            g_wseq = pref_kick_op(1, dst, static_cast<const uint8_t *>(next), (size_t)nbytes);
            if (g_wseq == 0) {
                copy_add(dst, next, (size_t)nbytes);
            }
        }
    }
}

static int keep_prefix(const uint8_t *input0, int row_b, int in_h)
{
    if (g_keep_in == input0 && g_keep_bytes > 0) {
        return g_keep_bytes;
    }
    int rows = row_b > 0 ? (100 * 1024) / row_b : 0;
    if (rows > in_h) {
        rows = in_h;
    }
    if (rows <= 0) {
        return 0;
    }
    copy_add(g_scratch, input0, (size_t)rows * (size_t)row_b);
    g_keep_in = input0;
    g_keep_bytes = rows * row_b;
    return g_keep_bytes;
}

static void psram_rows(ConvArgsType &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes,
                       const uint8_t *input0, int half)
{
    for (int oy = 0; oy < args.output_height; ++oy) {
        if (oy + 1 < args.output_height && pref_idle()) {
            if (half) {
                pref_half_new(args, input0, oy, oy + 1);
            } else {
                pref_new_rows(args, input0, oy, oy + 1, 0);
            }
        }
        const int64_t tf = esp_timer_get_time();
        compute_psram_row(args, body, border, feat_bytes, oy, input0);
        g_fall_us[dma_core()] += esp_timer_get_time() - tf;
    }
}

static void sram_rows(ConvArgsType &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes,
                      const uint8_t *input0, int row_b, uint8_t *slot, int cap, int async_tail)
{
    hold_init(slot, cap, row_b, input0);
    for (int oy = 0; oy < args.output_height; ++oy) {
        int y_copy = 0;
        int ncopy = 0;
        int local_pad = 0;
        dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
        uint8_t *band = hold_window(input0, y_copy, ncopy);
        if (async_tail && oy + 1 < args.output_height) {
            int y2 = 0;
            int n2 = 0;
            int p2 = 0;
            dma_row_span(args, oy + 1, &y2, &n2, &p2);
            hold_arm_next(input0, y2, n2);
        }
        const int64_t tf = esp_timer_get_time();
        if (band != nullptr) {
            dma_compute_group_row(args, body, border, feat_bytes, oy, band);
        } else {
            compute_psram_row(args, body, border, feat_bytes, oy, input0);
        }
        g_fall_us[dma_core()] += esp_timer_get_time() - tf;
    }
    hold_finish_dma();
}

static void band_rows(ConvArgsType &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes,
                      const uint8_t *input0, int row_b)
{
    uint8_t *band[2] = {g_scratch, g_scratch + 48 * 1024};
    int seq = 0;
    auto load = [&](int oy, uint8_t *dst, bool async_copy) -> int {
        int y_copy = 0;
        int ncopy = 0;
        int local_pad = 0;
        dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
        const uint8_t *src = input0 + (size_t)y_copy * (size_t)row_b;
        const size_t n = (size_t)ncopy * (size_t)row_b;
        if (!async_copy) {
            copy_add(dst, src, n);
            return 0;
        }
        const int kicked = pref_kick_op(1, dst, src, n);
        if (kicked != 0) {
            return kicked;
        }
        copy_add(dst, src, n);
        return 0;
    };
    load(0, band[0], false);
    for (int oy = 0; oy < args.output_height; ++oy) {
        int next = 0;
        if (oy + 1 < args.output_height && pref_idle()) {
            next = load(oy + 1, band[(oy + 1) & 1], true);
        }
        const int64_t tf = esp_timer_get_time();
        dma_compute_group_row(args, body, border, feat_bytes, oy, band[oy & 1]);
        g_fall_us[dma_core()] += esp_timer_get_time() - tf;
        if (next != 0) {
            pref_wait_limit(next, 200);
        }
        seq = next;
    }
    (void)seq;
}

static bool row_inside_keep(int y, int n, int row_b)
{
    if (y < 0 || n <= 0 || g_keep_bytes <= 0 || row_b <= 0) {
        return false;
    }
    const int end = (y + n) * row_b;
    return end <= g_keep_bytes && y * row_b >= 0;
}

// 大核的 10 组方案。0 仍走原来的 touch。返回 true 表示这一组已经算完。
static bool try_exp_group(ConvArgsType &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes, int filt_bytes,
                          const void *filter0, int g, int groups, int group_elems, int nbytes)
{
    if (g_plan <= 0 || g_plan > 9 || !g_stage_weights || feat_bytes != 1 || !dma_row_view_ok(args)) {
        return false;
    }
    if (nbytes < 16 * 1024 || nbytes > 36 * 1024) {
        return false;
    }
    const uint8_t *input0 = static_cast<const uint8_t *>(args.input_element);
    const int row_b = args.input_width * args.input_channel;
    if (row_b <= 0 || input0 == nullptr) {
        return false;
    }
    int max_n = 0;
    for (int oy = 0; oy < args.output_height; ++oy) {
        int y_copy = 0;
        int ncopy = 0;
        int local_pad = 0;
        dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
        if (ncopy > max_n) {
            max_n = ncopy;
        }
    }
    const int win_bytes = max_n * row_b;
    if (win_bytes <= 0 || win_bytes > 48 * 1024) {
        return false;
    }
    if (g == 0) {
        g_slot_win++;
    }
    const bool want_wpre = g_plan == 2 || g_plan == 8;
    if (want_wpre) {
        wpre_begin(args, filter0, g, groups, group_elems, filt_bytes, nbytes);
    } else {
        stage_filter_heap(args, nbytes);
        g_wseq = 0;
    }
    if (g_plan == 1) {
        psram_rows(args, body, border, feat_bytes, input0, 1);
        return true;
    }
    if (g_plan == 2) {
        psram_rows(args, body, border, feat_bytes, input0, 0);
        return true;
    }
    if (g_plan == 3) {
        sram_rows(args, body, border, feat_bytes, input0, row_b, g_scratch, 100 * 1024, 0);
        return true;
    }
    if (g_plan == 4) {
        band_rows(args, body, border, feat_bytes, input0, row_b);
        return true;
    }
    if (g_plan == 5 || g_plan == 6 || g_plan == 9) {
        keep_prefix(input0, row_b, args.input_height);
    }
    if (g_plan == 5) {
        for (int oy = 0; oy < args.output_height; ++oy) {
            int y_copy = 0;
            int ncopy = 0;
            int local_pad = 0;
            dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
            const int64_t tf = esp_timer_get_time();
            if (row_inside_keep(y_copy, ncopy, row_b)) {
                dma_compute_group_row(args, body, border, feat_bytes, oy, g_scratch + (size_t)y_copy * (size_t)row_b);
            } else {
                if (oy + 1 < args.output_height && pref_idle()) {
                    pref_new_rows(args, input0, oy, oy + 1, 0);
                }
                compute_psram_row(args, body, border, feat_bytes, oy, input0);
            }
            g_fall_us[dma_core()] += esp_timer_get_time() - tf;
        }
        return true;
    }
    if (g_plan == 6) {
        for (int oy = 0; oy < args.output_height; ++oy) {
            int y_copy = 0;
            int ncopy = 0;
            int local_pad = 0;
            dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
            if (row_inside_keep(y_copy, ncopy, row_b)) {
                const int64_t tf = esp_timer_get_time();
                dma_compute_group_row(args, body, border, feat_bytes, oy, g_scratch + (size_t)y_copy * (size_t)row_b);
                g_fall_us[dma_core()] += esp_timer_get_time() - tf;
                continue;
            }
            hold_init(g_scratch + 100 * 1024, 36 * 1024, row_b, input0);
            uint8_t *band = hold_window(input0, y_copy, ncopy);
            const int64_t tf = esp_timer_get_time();
            if (band != nullptr) {
                dma_compute_group_row(args, body, border, feat_bytes, oy, band);
            } else {
                compute_psram_row(args, body, border, feat_bytes, oy, input0);
            }
            g_fall_us[dma_core()] += esp_timer_get_time() - tf;
        }
        return true;
    }
    if (g_plan == 7) {
        sram_rows(args, body, border, feat_bytes, input0, row_b, g_scratch, 100 * 1024, 1);
        return true;
    }
    if (g_plan == 8) {
        sram_rows(args, body, border, feat_bytes, input0, row_b, g_scratch, 100 * 1024, 1);
        return true;
    }
    for (int oy = 0; oy < args.output_height; ++oy) {
        int y_copy = 0;
        int ncopy = 0;
        int local_pad = 0;
        dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
        if (row_inside_keep(y_copy, ncopy, row_b)) {
            const int64_t tf = esp_timer_get_time();
            dma_compute_group_row(args, body, border, feat_bytes, oy, g_scratch + (size_t)y_copy * (size_t)row_b);
            g_fall_us[dma_core()] += esp_timer_get_time() - tf;
            continue;
        }
        hold_init(g_scratch + 100 * 1024, 36 * 1024, row_b, input0);
        uint8_t *band = hold_window(input0, y_copy, ncopy);
        if (oy + 1 < args.output_height) {
            int y2 = 0;
            int n2 = 0;
            int p2 = 0;
            dma_row_span(args, oy + 1, &y2, &n2, &p2);
            if (!row_inside_keep(y2, n2, row_b)) {
                hold_arm_next(input0, y2, n2);
            }
        }
        const int64_t tf = esp_timer_get_time();
        if (band != nullptr) {
            dma_compute_group_row(args, body, border, feat_bytes, oy, band);
        } else {
            compute_psram_row(args, body, border, feat_bytes, oy, input0);
        }
        g_fall_us[dma_core()] += esp_timer_get_time() - tf;
    }
    hold_finish_dma();
    return true;
}

// 输出通道按 16 个一组。一组权重先走完整张图，再换下一组，避免每个点都把整颗核扫出缓存。
static void conv_loop_pie(ConvArgsType &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes, int filt_bytes)
{
    note_heap();
    if (g_plan == 3 && g_stage_weights && feat_bytes == 1 && dma_row_view_ok(args) &&
        conv_loop_pie_slot(args, body, border, feat_bytes, filt_bytes)) {
        return;
    }
    const int lanes = feat_bytes > 0 ? 16 / feat_bytes : 0;
    const bool by_channel = lanes == 16 && args.n_div_x >= 1 && args.n_remainder == 0 && args.c_remainder == 0 &&
        args.activation_alpha_ptr == nullptr && args.filter_c == args.input_channel && args.filter_height > 0 &&
        args.filter_width > 0 &&         args.output_channel == args.n_div_x * lanes;
    if (feat_bytes == 1 && by_channel && conv_loop_pie_dma(args, body, border, feat_bytes, filt_bytes)) {
        return;
    }
    if (!by_channel || args.n_div_x <= 1) {
        int64_t tf = esp_timer_get_time();
        conv_loop_pie_map(args, body, border, feat_bytes, filt_bytes);
        g_fall_us[dma_core()] += esp_timer_get_time() - tf;
        return;
    }

    const int groups = args.n_div_x;
    const int group_elems = args.filter_height * args.filter_width * args.filter_c * lanes;
    const void *filter0 = args.filter_element;
    const void *filter_u0 = args.filter_element_unaligned;
    const void *bias0 = args.bias_element;
    void *factor0 = args.tie_filter_channel_factor;
    void *output0 = args.output_element;
    const int saved_oc = args.output_channel;
    const int saved_fh = args.filter_height;
    const int saved_fw = args.filter_width;
    const bool per_channel = args.mac_shift < 0;
    const int bias_bytes = (int)sizeof(int32_t);
    int weight_seq = 0;

    for (int g = 0; g < groups; ++g) {
        args.n_div_x = 1;
        args.output_channel = lanes;
        args.filter_height = saved_fh;
        args.filter_width = saved_fw;
        args.filter_element = conv_ptr_add(filter0, g * group_elems, filt_bytes);
        args.filter_element_unaligned = conv_ptr_add(filter_u0, g * group_elems, filt_bytes);
        if (bias0 != nullptr) {
            args.bias_element = conv_ptr_add(bias0, g * lanes, bias_bytes);
        }
        if (per_channel && factor0 != nullptr) {
            args.tie_filter_channel_factor = conv_ptr_add(factor0, g * lanes, feat_bytes);
        }
        args.output_element = conv_ptr_add(output0, g * lanes, feat_bytes);
        if (try_exp_group(args, body, border, feat_bytes, filt_bytes, filter0, g, groups, group_elems,
                          group_elems * filt_bytes)) {
            continue;
        }
        const int nbytes = group_elems * filt_bytes;
        const bool preload_w = g_plan >= 10 && g_stage_weights && nbytes > 0 && nbytes <= 36 * 1024;
        if (preload_w) {
            uint8_t *wb_pair[2] = {g_scratch, g_scratch + 36 * 1024};
            if (g == 0) {
                const int64_t t0 = esp_timer_get_time();
                memcpy(wb_pair[0], args.filter_element, (size_t)nbytes);
                g_copy_us[0] += esp_timer_get_time() - t0;
            } else {
                pref_wait_seq(weight_seq);
            }
            args.filter_element = wb_pair[g & 1];
            args.filter_element_unaligned = wb_pair[g & 1];
            weight_seq = 0;
            if (g + 1 < groups) {
                const void *next = conv_ptr_add(filter0, (g + 1) * group_elems, filt_bytes);
                weight_seq = pref_kick_op(1, wb_pair[(g + 1) & 1], static_cast<const uint8_t *>(next), (size_t)nbytes);
                if (weight_seq == 0) {
                    const int64_t t0 = esp_timer_get_time();
                    memcpy(wb_pair[(g + 1) & 1], next, (size_t)nbytes);
                    g_copy_us[0] += esp_timer_get_time() - t0;
                }
            }
        } else if (g_stage_weights) {
            stage_filter_heap(args, group_elems * filt_bytes);
        }
        const uint8_t *input0 = static_cast<const uint8_t *>(args.input_element);
        const int row_b = args.input_width * args.input_channel;
        int win_bytes = 0;
        if (g_stage_weights && row_b > 0 && dma_row_view_ok(args)) {
            int max_n = 0;
            for (int oy = 0; oy < args.output_height; ++oy) {
                int y_copy = 0;
                int ncopy = 0;
                int local_pad = 0;
                dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
                if (ncopy > max_n) {
                    max_n = ncopy;
                }
            }
            win_bytes = max_n * row_b;
        }
        // 2：输入窗口 DMA 进片内。3：再叠加核 1 预载下一组权重。0/1 仍从 PSRAM 读输入。
        const int band_cap = g_plan == 3 ? 32 * 1024 : 48 * 1024;
        const bool sram_win = g_plan >= 10 && win_bytes > 0 && win_bytes <= band_cap &&
            group_elems * filt_bytes >= 16 * 1024;
        if (sram_win) {
            if (g == 0) {
                g_slot_win++;
            }
            uint8_t *band[2] = {g_plan == 3 ? g_scratch + 72 * 1024 : g_scratch,
                                (g_plan == 3 ? g_scratch + 72 * 1024 : g_scratch) + band_cap};
            auto load_win = [&](int oy, uint8_t *dst, bool async_copy) -> int {
                int y_copy = 0;
                int ncopy = 0;
                int local_pad = 0;
                dma_row_span(args, oy, &y_copy, &ncopy, &local_pad);
                const uint8_t *src = input0 + (size_t)y_copy * (size_t)row_b;
                const size_t n = (size_t)ncopy * (size_t)row_b;
                if (async_copy && ((uintptr_t)src % 16) == 0 && ((uintptr_t)dst % 16) == 0 && (n % 16) == 0 &&
                    dma_memcpy_ready() &&
                    esp_async_memcpy(g_mcp, dst, const_cast<uint8_t *>(src), n, dma_done_cb, nullptr) == ESP_OK) {
                    return -1;
                }
                if (async_copy && g_plan != 3) {
                    const int seq = pref_kick_op(1, dst, src, n);
                    if (seq != 0) {
                        return seq;
                    }
                }
                const int64_t t0 = esp_timer_get_time();
                memcpy(dst, src, n);
                g_copy_us[0] += esp_timer_get_time() - t0;
                return 0;
            };
            load_win(0, band[0], false);
            for (int oy = 0; oy < args.output_height; ++oy) {
                int seq = 0;
                if (oy + 1 < args.output_height) {
                    seq = load_win(oy + 1, band[(oy + 1) & 1], true);
                }
                const int64_t tf = esp_timer_get_time();
                dma_compute_group_row(args, body, border, feat_bytes, oy, band[oy & 1]);
                g_fall_us[dma_core()] += esp_timer_get_time() - tf;
                if (seq < 0) {
                    const int64_t tw = esp_timer_get_time();
                    xSemaphoreTake(g_dma_sem, portMAX_DELAY);
                    g_wait_us[0] += esp_timer_get_time() - tw;
                } else if (seq != 0) {
                    pref_wait_seq(seq);
                }
            }
        } else if (g_stage_weights && dma_row_view_ok(args)) {
            bool can_touch = weight_seq == 0;
            for (int oy = 0; oy < args.output_height; ++oy) {
                if (!can_touch && oy > 0) {
                    pref_wait_seq(weight_seq);
                    weight_seq = 0;
                    can_touch = true;
                }
                if (can_touch && oy + 1 < args.output_height) {
                    pref_new_rows(args, input0, oy, oy + 1, 0);
                }
                int64_t tf = esp_timer_get_time();
                compute_psram_row(args, body, border, feat_bytes, oy, input0);
                g_fall_us[dma_core()] += esp_timer_get_time() - tf;
            }
            if (weight_seq != 0) {
                pref_wait_seq(weight_seq);
                weight_seq = 0;
            }
        } else {
            int64_t tf = esp_timer_get_time();
            conv_loop_pie_map(args, body, border, feat_bytes, filt_bytes);
            g_fall_us[dma_core()] += esp_timer_get_time() - tf;
        }
    }

    args.n_div_x = groups;
    args.output_channel = saved_oc;
    args.filter_height = saved_fh;
    args.filter_width = saved_fw;
    args.filter_element = filter0;
    args.filter_element_unaligned = filter_u0;
    args.bias_element = bias0;
    args.tie_filter_channel_factor = factor0;
    args.output_element = output0;
}

extern "C" void conv_pref_quiesce(void)
{
    exp_quiesce();
    if (g_pref_task == nullptr) {
        return;
    }
    while (g_pref_done < g_pref_seq) {
    }
    if (g_dma_sem != nullptr) {
        while (xSemaphoreTake(g_dma_sem, 0) == pdTRUE) {
        }
    }
}
#endif

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
static void conv_loop_c_grid(ConvArgsType &args,
                             conv_c_mac_fn_t mac_border,
                             conv_c_mac_fn_t mac_body,
                             conv_c_tail_fn_t tail,
                             void *buffer,
                             int feat_bytes,
                             int filt_bytes)
{
    void *input_ptr = args.input_element;
    void *output_ptr = args.output_element;
    ConvRegions r = conv_regions(args);

    int filter_h = args.filter_height;
    int filter_w = args.filter_width;
    const void *filter_ptr = args.filter_element;
    void *input_y_real;
    void *input_x_real;
    const void *filter_ptr_y;
    void *output_yx = output_ptr;
    int filter_c_n_offset = args.input_channel;
    int filter_c_n_ptr_offset = filter_c_n_offset;

    for (size_t output_y = 0; output_y < (size_t)r.n_h_head; output_y++) {
        args.filter_height =
            filter_h - ((args.padding_h_head - (int)output_y * args.stride_y) + args.dilation_h - 1) / args.dilation_h;
        int filter_height_excess = filter_h -
            (args.input_height + (args.padding_h_head - (int)output_y * args.stride_y) + args.dilation_h - 1) /
                args.dilation_h;
        if (filter_height_excess > 0) {
            args.filter_height -= filter_height_excess;
        } else {
            filter_height_excess = 0;
        }

        input_y_real = conv_ptr_add(input_ptr,
                                    args.input_y_offset *
                                        ((args.stride_y * (int)output_y +
                                          (filter_h - args.filter_height - filter_height_excess) * args.dilation_h) -
                                         args.padding_h_head),
                                    feat_bytes);
        filter_ptr_y =
            conv_ptr_add(filter_ptr,
                         (filter_h - args.filter_height - filter_height_excess) * filter_w * filter_c_n_ptr_offset,
                         filt_bytes);
        args.filter_n_offset = (filter_w * (filter_h - args.filter_height)) * filter_c_n_offset;

        for (size_t output_x = 0; output_x < (size_t)r.n_w_head; output_x++) {
            args.filter_width = filter_w -
                ((args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) / args.dilation_w;
            int filter_width_excess = filter_w -
                (args.input_width + (args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) /
                    args.dilation_w;
            if (filter_width_excess > 0) {
                args.filter_width -= filter_width_excess;
            } else {
                filter_width_excess = 0;
            }

            input_x_real = conv_ptr_add(input_y_real,
                                        args.input_channel *
                                            ((args.stride_x * (int)output_x +
                                              (filter_w - args.filter_width - filter_width_excess) * args.dilation_w) -
                                             args.padding_w_head),
                                        feat_bytes);
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            args.filter_element = conv_ptr_add(
                filter_ptr_y, (filter_w - args.filter_width - filter_width_excess) * filter_c_n_ptr_offset, filt_bytes);
            mac_border(buffer, input_x_real, args);
            tail(output_yx, buffer, args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
        }

        input_x_real = conv_ptr_add(
            input_y_real, args.input_channel * (args.stride_x * r.n_w_head - args.padding_w_head), feat_bytes);
        args.filter_width = filter_w;
        args.filter_y_offset = 0;
        args.filter_element = filter_ptr_y;
        for (size_t output_x = 0; output_x < (size_t)r.n_w_body; output_x++) {
            mac_border(buffer, input_x_real, args);
            tail(output_yx, buffer, args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }

        for (size_t output_x = 0; output_x < (size_t)r.n_w_tail; output_x++) {
            args.filter_width = (args.padding_w_head + args.input_width -
                                 (r.n_w_head + r.n_w_body + (int)output_x) * args.stride_x + args.dilation_w - 1) /
                args.dilation_w;
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            mac_border(buffer, input_x_real, args);
            tail(output_yx, buffer, args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }
    }

    args.filter_height = filter_h;
    input_y_real =
        conv_ptr_add(input_ptr, args.input_y_offset * ((args.stride_y * r.n_h_head) - args.padding_h_head), feat_bytes);
    filter_ptr_y = filter_ptr;
    args.filter_n_offset = 0;

    for (size_t output_y = 0; output_y < (size_t)r.n_h_body; output_y++) {
        for (size_t output_x = 0; output_x < (size_t)r.n_w_head; output_x++) {
            args.filter_width = filter_w -
                ((args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) / args.dilation_w;
            int filter_width_excess = filter_w -
                (args.input_width + (args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) /
                    args.dilation_w;
            if (filter_width_excess > 0) {
                args.filter_width -= filter_width_excess;
            } else {
                filter_width_excess = 0;
            }

            input_x_real = conv_ptr_add(input_y_real,
                                        args.input_channel *
                                            ((args.stride_x * (int)output_x +
                                              (filter_w - args.filter_width - filter_width_excess) * args.dilation_w) -
                                             args.padding_w_head),
                                        feat_bytes);
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            args.filter_element = conv_ptr_add(
                filter_ptr_y, (filter_w - args.filter_width - filter_width_excess) * filter_c_n_ptr_offset, filt_bytes);
            mac_border(buffer, input_x_real, args);
            tail(output_yx, buffer, args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
        }

        input_x_real = conv_ptr_add(
            input_y_real, args.input_channel * (args.stride_x * r.n_w_head - args.padding_w_head), feat_bytes);
        args.filter_width = filter_w;
        args.filter_y_offset = 0;
        args.filter_element = filter_ptr_y;
        for (size_t output_x = 0; output_x < (size_t)r.n_w_body; output_x++) {
            mac_body(buffer, input_x_real, args);
            tail(output_yx, buffer, args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }

        for (size_t output_x = 0; output_x < (size_t)r.n_w_tail; output_x++) {
            args.filter_width = (args.padding_w_head + args.input_width -
                                 (r.n_w_head + r.n_w_body + (int)output_x) * args.stride_x + args.dilation_w - 1) /
                args.dilation_w;
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            mac_border(buffer, input_x_real, args);
            tail(output_yx, buffer, args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }
        input_y_real = conv_ptr_add(input_y_real, args.input_stride_y_offset, feat_bytes);
    }

    for (size_t output_y = 0; output_y < (size_t)r.n_h_tail; output_y++) {
        args.filter_height = (args.padding_h_head + args.input_height -
                              (r.n_h_head + r.n_h_body + (int)output_y) * args.stride_y + args.dilation_h - 1) /
            args.dilation_h;
        args.filter_n_offset = (filter_w * (filter_h - args.filter_height)) * filter_c_n_offset;

        for (size_t output_x = 0; output_x < (size_t)r.n_w_head; output_x++) {
            args.filter_width = filter_w -
                ((args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) / args.dilation_w;
            int filter_width_excess = filter_w -
                (args.input_width + (args.padding_w_head - (int)output_x * args.stride_x) + args.dilation_w - 1) /
                    args.dilation_w;
            if (filter_width_excess > 0) {
                args.filter_width -= filter_width_excess;
            } else {
                filter_width_excess = 0;
            }

            input_x_real = conv_ptr_add(input_y_real,
                                        args.input_channel *
                                            ((args.stride_x * (int)output_x +
                                              (filter_w - args.filter_width - filter_width_excess) * args.dilation_w) -
                                             args.padding_w_head),
                                        feat_bytes);
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            args.filter_element = conv_ptr_add(
                filter_ptr_y, (filter_w - args.filter_width - filter_width_excess) * filter_c_n_ptr_offset, filt_bytes);
            mac_border(buffer, input_x_real, args);
            tail(output_yx, buffer, args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
        }

        input_x_real = conv_ptr_add(
            input_y_real, args.input_channel * (args.stride_x * r.n_w_head - args.padding_w_head), feat_bytes);
        args.filter_width = filter_w;
        args.filter_y_offset = 0;
        args.filter_element = filter_ptr_y;
        for (size_t output_x = 0; output_x < (size_t)r.n_w_body; output_x++) {
            mac_border(buffer, input_x_real, args);
            tail(output_yx, buffer, args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }

        for (size_t output_x = 0; output_x < (size_t)r.n_w_tail; output_x++) {
            args.filter_width = (args.padding_w_head + args.input_width -
                                 (r.n_w_head + r.n_w_body + (int)output_x) * args.stride_x + args.dilation_w - 1) /
                args.dilation_w;
            args.filter_y_offset = (filter_w - args.filter_width) * filter_c_n_offset;
            mac_border(buffer, input_x_real, args);
            tail(output_yx, buffer, args);
            output_yx = conv_ptr_add(output_yx, args.output_x_offset, feat_bytes);
            input_x_real = conv_ptr_add(input_x_real, args.input_stride_x_offset, feat_bytes);
        }
        input_y_real = conv_ptr_add(input_y_real, args.input_stride_y_offset, feat_bytes);
    }
}

static void conv_loop_c(ConvArgsType &args,
                        conv_c_mac_fn_t mac_border,
                        conv_c_mac_fn_t mac_body,
                        conv_c_tail_fn_t tail,
                        int feat_bytes,
                        int filt_bytes,
                        int buf_bytes)
{
    bool is_1x1 = conv_is_1x1(args);
    bool has_padding = conv_has_padding(args);

    if (is_1x1 || !has_padding) {
        void *input_ptr = args.input_element;
        void *output_ptr = args.output_element;
        int height = args.output_height;
        int width = args.output_width;

        if (is_1x1 && has_padding) {
            ConvRegions r = conv_regions(args);
            void *zeros = tool::calloc_aligned(args.output_channel, buf_bytes, MALLOC_CAP_DEFAULT);
            conv_each_1x1_pad(args, r, feat_bytes, [&](void *out) { tail(out, zeros, args); });
            heap_caps_free(zeros);
            conv_1x1_body_view(args, r, feat_bytes, &input_ptr, &output_ptr, &height, &width);
        }
        const bool fast = is_1x1 &&
            (feat_bytes == 2 ? conv2d_1x1_s16_fast(args, filt_bytes, input_ptr, output_ptr, height, width)
                             : conv2d_1x1_s8_fast(args, tail, input_ptr, output_ptr, height, width));
        if (!fast) {
            void *buffer = tool::calloc_aligned(args.output_channel, buf_bytes, MALLOC_CAP_DEFAULT);
            conv_loop_c_body(args, mac_body, tail, buffer, feat_bytes, input_ptr, output_ptr, height, width);
            heap_caps_free(buffer);
        }
        return;
    }
    void *buffer = tool::calloc_aligned(args.output_channel, buf_bytes, MALLOC_CAP_DEFAULT);
    conv_loop_c_grid(args, mac_border, mac_body, tail, buffer, feat_bytes, filt_bytes);
    heap_caps_free(buffer);
}
#endif

void conv2d(
    void *const args_ptr, quant_type_t quant, dl_kernel_erased_t fn0, dl_kernel_erased_t fn1, dl_kernel_erased_t fn2)
{
    if (!fn0) {
        ESP_LOGE("conv2d", "unbound Conv body kernel");
        return;
    }
#if CONFIG_PIE_V2_BOOST
    dl_esp32p4_cfg_round(ROUND_MODE_HALF_EVEN);
#endif
    ConvArgsType &args = *static_cast<ConvArgsType *>(args_ptr);
    if (!conv_is_1x1(args) && conv_has_padding(args) && !fn1) {
        ESP_LOGE("conv2d", "unbound Conv border kernel");
        return;
    }
    const int feat_bytes = conv_feature_bytes(quant);
    const int filt_bytes = conv_filter_bytes(quant);
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
    conv_loop_pie(
        args, reinterpret_cast<conv_pie_fn_t>(fn0), reinterpret_cast<conv_pie_fn_t>(fn1), feat_bytes, filt_bytes);
#else
    if (!fn2) {
        ESP_LOGE("conv2d", "unbound Conv tail kernel");
        return;
    }
    conv_loop_c(args,
                reinterpret_cast<conv_c_mac_fn_t>(fn1),
                reinterpret_cast<conv_c_mac_fn_t>(fn0),
                reinterpret_cast<conv_c_tail_fn_t>(fn2),
                feat_bytes,
                filt_bytes,
                conv_buffer_bytes(quant));
#endif
}

extern "C" void conv_dma_set_piece(int piece)
{
    g_dma_piece = piece > 0 ? (size_t)piece : 0;
}

extern "C" void conv_try_set(int skip_dma, int stage_weights, int use_dual)
{
    g_skip_dma = skip_dma ? 1 : 0;
    g_stage_weights = stage_weights ? 1 : 0;
    g_use_dual = use_dual ? 1 : 0;
}

extern "C" void conv_plan_set(int plan)
{
    g_plan = plan;
}

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
extern "C" void conv_pref_quiesce(void) {}
#endif

extern "C" int conv_use_dual(void)
{
    return g_use_dual;
}

extern "C" void conv_time_reset(void)
{
    for (int i = 0; i < 2; ++i) {
        g_wait_us[i] = 0;
        g_comp_us[i] = 0;
        g_copy_us[i] = 0;
        g_fall_us[i] = 0;
    }
    g_strip_h = 0;
    g_strip_kb = 0;
    g_strip_ping = 0;
    g_strip_rowb = 0;
    g_heap_kb = 0;
    g_heap_seen = 0;
    g_slot_win = 0;
    g_slot_full = 0;
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
    exp_reset_layer_state();
#endif
}

extern "C" void conv_slot_get(int *win, int *full, int *free_kb, int *big_kb)
{
    if (win != nullptr) {
        *win = g_slot_win;
    }
    if (full != nullptr) {
        *full = g_slot_full;
    }
    if (free_kb != nullptr) {
        *free_kb = g_strip_kb;
    }
    if (big_kb != nullptr) {
        *big_kb = g_heap_kb;
    }
}

extern "C" void conv_strip_get(int *h, int *kb, int *ping)
{
    if (h != nullptr) {
        *h = g_strip_h;
    }
    if (kb != nullptr) {
        *kb = g_strip_kb;
    }
    if (ping != nullptr) {
        *ping = g_heap_kb;
    }
}

extern "C" void conv_time_get(int *wait_ms, int *comp_ms, int *copy_ms, int *fall_ms)
{
    const int64_t wait_us = g_wait_us[0] + g_wait_us[1];
    const int64_t comp_us = g_comp_us[0] + g_comp_us[1];
    const int64_t copy_us = g_copy_us[0] + g_copy_us[1];
    const int64_t fall_us = g_fall_us[0] + g_fall_us[1];
    if (wait_ms) {
        *wait_ms = (int)(wait_us / 1000);
    }
    if (comp_ms) {
        *comp_ms = (int)(comp_us / 1000);
    }
    if (copy_ms) {
        *copy_ms = (int)(copy_us / 1000);
    }
    if (fall_ms) {
        *fall_ms = (int)(fall_us / 1000);
    }
}

} // namespace base
} // namespace dl
