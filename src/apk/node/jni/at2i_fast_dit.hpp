#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

namespace at2i {

using FastDitProgressFn = std::function<void(int done, int total, const std::string& msg)>;

bool fast_dit_is_available();

int64_t fast_dit_open(const std::string& w8_path, std::string& err);

void fast_dit_close(int64_t handle);

bool fast_dit_switch_weights(int64_t handle, const std::string& w8_path, std::string& err);

bool fast_dit_prepare(int64_t handle, int hw, int valid_text, std::string& err);

bool fast_dit_run_pass(
    int64_t handle,
    float* x_inout,
    const float* rope,
    const float* mod,
    int hw,
    int valid_text,
    std::atomic<bool>* cancel,
    FastDitProgressFn cb,
    std::string& summary_json,
    std::string& err);

}
