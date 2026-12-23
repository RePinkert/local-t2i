# ExecuTorch 广谱 ARM GPU 自动研究阶段记录

分支：`autoresearch/executorch-gpu`（基线 `main` @ `6b5dbb7`，`main` 未改动）
目标真机：天玑 9400+（Immortalis-G925 MC12）/ 骁龙 8+ Gen 1（Adreno 730）
工具链：`executorch==1.6.0`、`torch==2.15.0`、`torchao==0.18.0`、Lavapipe Vulkan 1.4.318（云端 CPU 仿真）
探针 APK 依赖：`org.pytorch:executorch-android-vulkan:1.7.0`（含 `arm64-v8a` `libexecutorch.so` 与 `VulkanBackend`、`et_vk.{rms_norm,sdpa,swiglu}`、`aten.{native_group_norm,convolution}`、`VK_KHR_shader_float16_int8`）

## 1. 模型真实架构摸底（官方 Hugging Face config 与源码）

- **MOSS-Image**（`OpenMOSS-Team/MOSS-Image-SFT`，同架构覆盖 Base/SFT/社区微调）：
  - DiT：42 层单流 Transformer，`dim=3072`、`ffn_dim=8192`、`num_heads=24`、`head_dim=128`、4D RoPE、共享 6 路 AdaLN、SiTU-GLU 门控前馈。原版时间步嵌入含 `float64` 正余弦与动态文本长度 `mask[i].bool()`。
  - Text Encoder（`Qwen3_5Model`）：32 层混合架构，每 4 层中有 3 层为 `linear_attention`（depthwise `conv1d` k=4 + Gated DeltaNet 递推），每第 4 层为 `full_attention`（`attn_output_gate=true`、`head_dim=256`、`GQA 16:4`、部分 RoPE 0.25）。
  - VAE（`AutoencoderKLFlux2`）：`decoder_block_out_channels=[96,192,384,384]`、GroupNorm(32)、SiLU、mid-block attention、nearest upsample。
- **Krea 2**（`CalamitousFelicitousness/Krea-2-Turbo-Diffusers`，同架构覆盖 Base/Turbo/社区微调）：
  - DiT：28 层单流 Transformer，12.9B，`features=6144`、`heads=48`、`kvheads=12`（4:1 GQA）、零中心 `Krea2RMSNorm`（`weight + 1.0`）、QK-Norm、learned sigmoid 输出门控、3 轴 RoPE（`repeat_interleave_real=True`）、12 层文本融合模块（`Krea2TextFusion`）。
  - Text Encoder（`Qwen3VLModel`）：36 层纯 GQA（32:8），`hidden=2560`。
  - VAE（`AutoencoderKLQwenImage`）：含因果 `Conv3d`（5D 张量 `[B, C, T, H, W]`，文生图场景下 `T=1`）。

## 2. Phase 1 实验账本（目标：最大化 score，最高 1000.0）

| 提交 | 总分 | 导出通过 | `vk_node_ratio` | `heavy_fb` | `.pte` (MB) | `mem_plan` (MB) | 状态 | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `df05500` | 773.42 | 7/7 | 0.7461 | 5 | 17.843 | 1.816 | keep | Exp 0 基线：默认 `VulkanPartitioner` (FP32) |
| `a9d1da1` | 50.00 | 0/7 | 0.0000 | 6 | 0.000 | 0.000 | crash | Exp 1：`ExportPass` 元数据错误与 `assert_tensor_metadata` |
| `fb4e9ea` | 535.33 | 5/7 | 0.5258 | 7 | 12.140 | 1.146 | discard | Exp 1b：`args` 漏掉 `float64`，`rms_norm` buffer 触发 `FusePatternsPass` 崩溃 |
| `a2b02f2` | 813.38 | 7/7 | 0.8459 | 5 | 17.829 | 1.440 | keep | Exp 2：修 `args` `fp64` 并以字面量 `eps` 触发融合 `et_vk.rms_norm.default` |
| `d019be8` | 924.21 | 7/7 | 0.8730 | 1 | 17.836 | 1.166 | keep | Exp 3：`cumsum` 改下三角矩阵乘、5D RoPE `stack` 降 4D、局部 `Conv3d` 折叠 |
| `1ead391` | **1000.00** | **7/7** | **1.0000** | **0** | 17.832 | **0.979** | keep | Exp 4：单帧因果 `Conv3d(T=1)` 整链折叠为 4D，7/7 单分区零回退 |

说明：全部改写为模型无关的通用 ATen FX pass，未修改任何 ExecuTorch C++ 源码或自定义 shader；未按模型名分支。

## 3. 数值对齐验证（对比原版未改写 PyTorch eager）

| 模块 | MAE | Max Abs Err | 结论 |
| --- | --- | --- | --- |
| `moss_dit_block` | `0.00e+00` | `0.00e+00` | 逐比特一致 |
| `moss_rope_time` | `1.03e-08` | `4.47e-08` | `fp64 -> fp32` 数值无损 |
| `moss_te_hybrid` | `2.50e-08` | `4.77e-07` | 下三角 `matmul` 替代 `cumsum` 精确 |
| `moss_vae_block` | `0.00e+00` | `0.00e+00` | 逐比特一致 |
| `krea2_dit_block` | `0.00e+00` | `0.00e+00` | 逐比特一致 |
| `krea2_text_fusion` | `0.00e+00` | `0.00e+00` | 逐比特一致 |
| `krea2_vae_block` | `1.22e-07` | `1.07e-06` | `T=1` 因果 `Conv3d -> Conv2d` 精确 |

## 4. 真实宽度实测与手机端探针 APK

- **真实宽度 `MOSSDiTBlock`（`dim=3072, ffn=8192, heads=24`, FP16）**：
  - `pte_mb`: **216.04 MB/层**（42 层约 9.07 GB FP16，需在 Phase 2 验证 INT4 量化压缩到约 2.3~2.5 GB 以适配 8~12 GB 手机）
  - `mem_plan_mb`: **0.80 MB**，`vk_node_ratio`: **1.0000**，`heavy_fallback_count`: **0**，CPU 导出耗时 **21.03 s**。
- **独立探针 APK**（`artifacts/et-vk-probe.apk`，不进版本库，42.3 MB / `42282079` bytes）：
  - 包名 `com.at2i.etprobe`（与正式版 `com.at2i.node` 隔离），免 root、无网络权限、无后台服务。
  - 已通过 `apksigner verify`（v3 签名）与 `zipalign -c -P 16 4`（16 KB 页对齐，适配 Android 15/16）。
  - 内置上述全部 7 个 100% Vulkan `.pte` 子图及参考输入输出，运行后输出带 `ctx: "app"`、`soc_model`、`load_ms`、`first_ms`、`warm_avg_ms`、`mae`、`vm_hwm_kb` 与 ExecuTorch 日志的 JSON，可一键复制回贴。

## 5. 待真机验证与 Phase 2 过夜研究路线

- **云端无法替代的真机验证项**：Adreno 730（骁龙 8+ Gen 1）与 Immortalis-G925（天玑 9400+）上的实际 GLSL 着色器编译、FP16 支持与驱动稳定性、`1.6.0` `.pte` 与 `1.7.0` `libexecutorch.so` 运行期 schema 兼容性、真实端到端延迟与 `VmHWM` 峰值内存。
- **Phase 2 定时唤醒任务（每轮 3~5 个有界实验，严守 5 小时额度窗口）**：
  1. **2A（量化）**：接入 `torchao` INT4 group-wise / INT8 dynamic 量化，测试 `vk_node_ratio`、`heavy_fb` 与 `.pte` 体积压缩率。
  2. **2B（ExecuTorch Native `.ptn` 与 Krea 2 真实宽度）**：评估 `executorch.exir.native.to_native` + GGUF k-quant 元数据路线；测 `Krea2DiTBlock` 真实宽度（`features=6144, ffn=24576`）与 `external_constants_max_data_bytes` `.ptd` 外置权重分片。
  3. **2C（大分辨率与驱动加固）**：测 `seq=1024/4096`（1K/FHD 潜空间）内存规划与 `texture_limits` / `force_fp16` 风险；验证 chunked `cumsum`（避免 `O(S^2)`）；升级探针 APK 至 v0.2（启用 v2+v3 签名并纳入量化 `.pte`）。
  4. **2D（汇总交接）**：汇总全部对比数据、核对仓库门禁并推送研究分支。
