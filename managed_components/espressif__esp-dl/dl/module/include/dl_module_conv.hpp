#pragma once

#include "dl_base_conv2d.hpp"
#include "dl_base_conv_args.hpp"
#include "dl_base_conv_select.hpp"
#include "dl_base_depthwise_conv2d.hpp"
#include "dl_module_base.hpp"
#include <string>
#include <typeinfo>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace dl {
namespace module {

/**
 * @brief Activation(Conv(input, filter) + bias).
 *
 */
class Conv : public Module {
private:
    std::vector<int> m_dilations;
    std::vector<int> m_strides;
    const int m_group;
    activation_type_t activation; /*!< activation of Conv, if you don't specify anything, no activation is applied */
    std::vector<int> m_pads;      /*!< pads size needed in [top, bottom, left, right] of this operation */
    bool is_bias_reseted;
    dl_kernel_erased_t m_fn[3] = {};

    void reset_bias(ModelContext *context)
    {
        if (is_bias_reseted == false) {
            if (m_inputs_index.size() == 3) {
                TensorBase *bias = context->get_tensor(m_inputs_index[2]);
                if (bias) {
                    bias->reset_bias_layout(quant_type, m_group != 1);
                }
            }
            is_bias_reseted = true;
        }
    }

public:
    /**
     * @brief Construct a new Conv object.
     *
     * @param activation      activation of Conv, if you don't specify anything, no activation is applied
     * @param pads            the shape must be 2 or 4, the value of each position is: [pads top, pads bottom, pads
     * left, pads right]
     * @param dilations       dilation value along each spatial axis of the filter
     * @param strides         stride along each spatial axis
     * @param group           group of Conv
     * @param name            name of module
     */
    Conv(activation_type_t activation = Linear,
         std::vector<int> pads = {},
         std::vector<int> dilations = {},
         std::vector<int> strides = {},
         const char *name = NULL,
         const int group = 1,
         quant_type_t quant_type = QUANT_TYPE_NONE) :
        Module(name, MODULE_NON_INPLACE, quant_type),
        m_dilations(dilations),
        m_strides(strides),
        m_group(group),
        activation(activation),
        m_pads(pads)
    {
        is_bias_reseted = false;
    }

    /**
     * @brief Destroy the Conv object.
     *
     */
    ~Conv() {}

    /**
     * @brief Calculate the output shape
     *
     * @param input_shape The shape of inputs
     *
     * @return output shape
     */
    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes)
    {
        assert(input_shapes.size() >= 2);
        assert(input_shapes[0].size() == 3 || input_shapes[0].size() == 4);
        std::vector<int> input_shape = input_shapes[0];
        std::vector<int> filter_shape = input_shapes[1];
        std::vector<int> output_shape = input_shape;

        // refer to https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
        output_shape[1] =
            (input_shape[1] + m_pads[0] + m_pads[1] - m_dilations[0] * (filter_shape[0] - 1) - 1) / m_strides[0] + 1;
        if (input_shape.size() == 3) {
            output_shape[2] = m_group == 1 ? filter_shape[2] : input_shape[2];
        } else if (input_shape.size() == 4) {
            output_shape[2] =
                (input_shape[2] + m_pads[2] + m_pads[3] - m_dilations[1] * (filter_shape[1] - 1) - 1) / m_strides[1] +
                1;
            output_shape[3] = m_group == 1 ? filter_shape[3] : input_shape[3];
        }

        return {output_shape};
    }

    void forward_args(void *args)
    {
        if (m_group == 1) {
            base::conv2d(args, quant_type, m_fn[0], m_fn[1], m_fn[2]);
        } else {
            base::depthwise_conv2d(args, quant_type, m_fn[0], m_fn[1], m_fn[2]);
        }
    }

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO)
    {
        reset_bias(context);

        TensorBase *input = context->get_tensor(m_inputs_index[0]);
        TensorBase *filter = context->get_tensor(m_inputs_index[1]);
        TensorBase *bias = nullptr;
        if (m_inputs_index.size() == 3) {
            bias = context->get_tensor(m_inputs_index[2]);
        }
        TensorBase *output = context->get_tensor(m_outputs_index[0]);

        base::ConvOpArgs m_args(output,
                                input,
                                m_pads,
                                filter,
                                m_strides,
                                m_dilations,
                                m_group,
                                bias,
                                this->activation,
                                nullptr,
                                mode,
                                quant_type); // do not support RReLU and Leaky RelU
        int task_size = m_args.size();
        if (task_size < 1 ||
            !base::dl_conv_ensure_kernels(m_fn, m_args.get_args(0), m_group != 1, quant_type, "Conv")) {
            return;
        }
        if (task_size == 1) { // single task
            forward_args((void *)&m_args.get_args(0));
        } else if (task_size == 2 && m_group != 1) {
            // 深度卷积留在当前核上顺序做两半，避免硬件循环寄存器把后面的普通卷积打成非法指令。
            forward_args((void *)&m_args.get_args(0));
            forward_args((void *)&m_args.get_args(1));
        } else if (task_size == 2) { // multi task, use semaphore to maintain synchronization.
            // 两个核同时算同一组 16 个输出通道，各算一半行。组与组之间再往下走。
            base::ConvArgsType &top = m_args.get_args(0);
            const int feat_bytes = base::conv_feature_bytes(quant_type);
            const int filt_bytes = base::conv_filter_bytes(quant_type);
            const int lanes = feat_bytes > 0 ? 16 / feat_bytes : 0;
            const bool lockstep = m_group == 1 && lanes == 16 && top.n_div_x > 1 && top.n_remainder == 0 &&
                top.c_remainder == 0 && top.activation_alpha_ptr == nullptr && top.filter_c == top.input_channel &&
                top.filter_height > 0 && top.filter_width > 0 && top.output_channel == top.n_div_x * lanes;
            if (!lockstep) {
                module_forward_dual_core(this, (void *)&m_args.get_args(0), (void *)&m_args.get_args(1));
            } else {
                const base::ConvArgsType saved0 = m_args.get_args(0);
                const base::ConvArgsType saved1 = m_args.get_args(1);
                const int groups = saved0.n_div_x;
                const int group_elems = saved0.filter_height * saved0.filter_width * saved0.filter_c * lanes;
                const int bias_bytes = (int)sizeof(int32_t);
                const bool per_channel = saved0.mac_shift < 0;
                const base::ConvArgsType *saved[2] = {&saved0, &saved1};
                for (int g = 0; g < groups; ++g) {
                    for (int t = 0; t < 2; ++t) {
                        base::ConvArgsType &task = m_args.get_args(t);
                        task = *saved[t];
                        task.n_div_x = 1;
                        task.output_channel = lanes;
                        task.filter_element =
                            base::conv_ptr_add(saved[t]->filter_element, g * group_elems, filt_bytes);
                        task.filter_element_unaligned =
                            base::conv_ptr_add(saved[t]->filter_element_unaligned, g * group_elems, filt_bytes);
                        if (saved[t]->bias_element != nullptr) {
                            task.bias_element = base::conv_ptr_add(saved[t]->bias_element, g * lanes, bias_bytes);
                        }
                        if (per_channel && saved[t]->tie_filter_channel_factor != nullptr) {
                            task.tie_filter_channel_factor =
                                base::conv_ptr_add(saved[t]->tie_filter_channel_factor, g * lanes, feat_bytes);
                        }
                        task.output_element = base::conv_ptr_add(saved[t]->output_element, g * lanes, feat_bytes);
                    }
                    module_forward_dual_core(this, (void *)&m_args.get_args(0), (void *)&m_args.get_args(1));
                }
            }
        } else {
            ESP_LOGE("Conv", "Only support task size is 1 or 2, currently task size is %d", task_size);
        }
    }

    /**
     * @brief deserialize Conv module instance by node serialization information
     */
    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name)
    {
        Module *conv_op = nullptr;

        std::vector<int> pads;
        std::vector<int> strides;
        std::vector<int> dilations;
        int group = 1;
        activation_type_t activation_type;
        quant_type_t quant_type = QUANT_TYPE_NONE;
        std::string quant_type_str;
        fbs_model->get_operation_attribute(node_name, "pads", pads);
        fbs_model->get_operation_attribute(node_name, "strides", strides);
        fbs_model->get_operation_attribute(node_name, "dilations", dilations);
        fbs_model->get_operation_attribute(node_name, "group", group);
        fbs_model->get_operation_attribute(node_name, "activation", activation_type);
        // Prebuilt fbs_model only maps S8/S16/F32. Read the raw string first so
        // W8A16 is not lost if the library treats it as unknown.
        if (fbs_model->get_operation_attribute(node_name, "quant_type", quant_type_str) == ESP_OK &&
            quant_type_str == "W8A16") {
            quant_type = QUANT_TYPE_SYMM_W8A16;
        } else {
            fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);
        }

        // Create module
        if (quant_type == QUANT_TYPE_SYMM_8BIT || quant_type == QUANT_TYPE_SYMM_16BIT ||
            quant_type == QUANT_TYPE_SYMM_W8A16) {
            if (pads.size() == 4) {
                pads = {pads[0], pads[2], pads[1], pads[3]};
            } else if (pads.size() == 0) {
                pads = {0, 0, 0, 0};
            }
            conv_op = new Conv(activation_type, pads, dilations, strides, node_name.c_str(), group, quant_type);
        }

        return conv_op;
    }

    void print()
    {
        ESP_LOGI("Conv",
                 "pads: %s, strides: %s, dilations: %s, group: %d, activation: %s, "
                 "quant_type: %s.",
                 vector_to_string(m_pads).c_str(),
                 vector_to_string(m_strides).c_str(),
                 vector_to_string(m_dilations).c_str(),
                 m_group,
                 activation_type_to_string(activation),
                 quant_type_to_string(quant_type));
    }

    // void set_preload_addr(void *addr, size_t size)
    // {
    //     size_t offset = 0;
    //     if (this->filter) {
    //         offset = this->filter->set_preload_addr(addr, size);
    //     }
    //     if (this->bias) {
    //         this->bias->set_preload_addr((void *)((char *)addr + offset), size - offset);
    //     }
    // }

    // void preload()
    // {
    //     // printf("preload filter and bias!");
    //     if (filter)
    //         filter->preload();
    //     if (bias)
    //         bias->preload();
    // }

    // void reset()
    // {
    //     this->m_inputs_index.clear();
    //     this->m_outputs_index.clear();
    //     this->filter->cache = nullptr;
    //     if (this->bias != nullptr) {
    //         this->bias->cache = nullptr;
    //     }
    // }
};
} // namespace module
} // namespace dl
