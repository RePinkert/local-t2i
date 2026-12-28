#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace at2i {

using ProgressFn = std::function<void(int64_t done, int64_t total, const std::string& msg)>;

struct LoraSpec {
    int fd = -1;
    float strength = 1.0f;
};

std::string inspect_safetensors_fd(int fd, const std::string& display_name, int64_t known_size = -1);

bool compile_pte_from_fd(
    int src_fd,
    const std::string& at2t_gz_path,
    const std::string& out_pte_path,
    int layer_base,
    const std::string& prefix_override,
    bool has_convrot_override,
    bool force_convrot,
    int convrot_gs_override,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err);

bool compile_pte_with_loras_fd(
    int src_fd,
    const std::string& at2t_gz_path,
    const std::string& out_pte_path,
    int layer_base,
    const std::string& prefix_override,
    bool has_convrot_override,
    bool force_convrot,
    int convrot_gs_override,
    const std::vector<LoraSpec>& loras,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err);

bool compile_dit_lora_from_pte(
    const std::string& base_pte_path,
    const std::string& at2t_gz_path,
    const std::string& out_pte_path,
    int layer_base,
    const std::vector<LoraSpec>& loras,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err);

bool compile_dit_lora_bypass_from_pte(
    const std::string& base_pte_path,
    const std::string& base_at2t_gz_path,
    const std::string& lora_at2t_gz_path,
    const std::string& out_pte_path,
    int layer_base,
    const std::vector<LoraSpec>& loras,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err);

bool compile_dit_w8_cache_from_fd(
    int src_fd,
    const std::string& out_w8_path,
    const std::vector<LoraSpec>& loras,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err);

bool repack_quant(
    const std::string& src_pte_path,
    const std::string& src_at2t_gz,
    const std::string& dst_at2t_gz,
    const std::string& dst_pte_path,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err);

bool compile_embed_bin_fd(
    int src_fd,
    const std::string& out_bin_path,
    const std::string& embed_prefix_override,
    bool has_convrot_override,
    bool force_convrot,
    int convrot_gs_override,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err);

bool compile_vae_bn_fd(
    int src_fd,
    const std::string& out_bin_path,
    const std::string& vae_prefix_override,
    std::string& err);

bool repack_dit_resolution(
    const std::string& src_pte_path,
    const std::string& src_at2t_gz,
    const std::string& dst_at2t_gz,
    const std::string& dst_pte_path,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err);

std::string sha256_fd(
    int fd,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err);

void inverse_regular_hadamard_rows(
    float* data,
    int rows,
    int cols,
    int group_size);

void quantize_q4_group128_row(
    const float* w_row,
    int cols,
    int group_size,
    uint8_t* packed_row,
    float* scales_transposed,
    int32_t* sums_transposed,
    int row_idx,
    int scale_stride,
    int sum_stride);

}
