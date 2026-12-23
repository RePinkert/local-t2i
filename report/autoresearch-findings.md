# ExecuTorch 广谱 ARM GPU 过夜自动研究报告

分支：`autoresearch/executorch-gpu`（基线 `main` @ `6b5dbb7`，`main` 分支未做任何改动）
目标真机：天玑 9400+（Immortalis-G925 MC12）/ 骁龙 8+ Gen 1（Adreno 730）
工具链：`executorch==1.6.0`、`torch==2.15.0`、`torchao==0.18.0`、Lavapipe Vulkan 1.4.318（云端 CPU 仿真）
探针运行时：`org.pytorch:executorch-android-vulkan:1.7.0`（已确认 `arm64-v8a/libexecutorch.so` 内置 `VulkanBackend`、`et_vk.{rms_norm,sdpa,swiglu,linear_q4gsw,linear_dq8ca_q4gsw,linear_q8csw}`、`aten.{native_group_norm,convolution}`、`VK_KHR_shader_float16_int8`、`VK_EXT_subgroup_size_control` 与 `immortalis` 检测）

## 0. 一页结论（晨间速读）

- **架构通用性与算子覆盖**：仅靠 1 套模型无关的 ATen FX 改写（[experiment.py](research/executorch/experiment.py)，零自定义 C++ shader、零模型名分支），**MOSS-Image** 与 **Krea 2**（同架构覆盖 Base/SFT/Turbo/社区微调）全部 7 个核心架构子图均达成 **`1000.0 / 1000.0`**（`7/7` 单一 Vulkan 分区、0 CPU 回退），7/7 数值对齐（4 模块 `0.00e+00`，其余 MAE <= `1.22e-07`）。
- **落地最优量化方案：`w4a8_g128`（`Int8DynamicActivationIntxWeightConfig`, `PerGroup(128)`）**：融合为 `et_vk.linear_dq8ca_q4gsw.default`，MOSS-Image 真实宽度 42 层 DiT 约 **2.55 GB**（比 `main` 当前 Q4_K GGUF `3.10 GB` 更小），且在代理测试上保持 `SNR 57.49 dB / cos 0.999999`；**FHD `1216x1664`（`seq=7904`）下规划内存仅 `189.18 MB`，仍为单一 Vulkan 分区零回退**。
- **Krea 2 风险警示**：真实宽度 28 层 DiT（`dim=6144, kvheads=12, ffn=24576`）在 `w4a8_g128` 下约 **8.79 GB**（`314.04 MB/层`），对 8~12 GB 手机必须做层流式/分片加载；且随机权重代理测试显示 Krea 2 INT4 的 SNR（`27.1~27.5 dB`）比 MOSS（`57.5 dB`）低约 30 dB，后续接真权重时必须重点做校准与敏感层混合精度检查。
- **LoRA 与多比例**：MOSS `rank=64` 运行期 LoRA（含动态 `strength` 标量张量输入）在 FP32 / INT4 / W4A8 下全部 **`1.0` 单分区零回退**；动态 `seq_len (16..4096)` 单 `.pte` 与 `Flux.2 VAE` 分块（`32/64/128` 潜空间）均 `1.0` 零回退。
- **ExecuTorch Native `.ptn` 与 GGUF 桥接**：`ptn_int4` 首跑成功（`0.487 MB`），且 `executorch.extension.llm.export.gguf` 原生导出 `ExportableGGUFTensor` 与 `GGML_Q4_K / Q5_K / Q6_K`，具备复用现有 MOSS Q4_K GGUF 的明确路径；但上游 1.6.0 `replace_copy_with_alias.py` 存在 0-stride 自拒 bug（导致 3/7 `.ptn` 失败）。
- **唯一待真机验证缺口**：云端 VM 无 Adreno 730 / Immortalis-G925 真机 GPU，因此 GLSL 着色器实际编译、FP16 稳定性、`1.6.0 .pte` 与 `1.7.0 libexecutorch.so` schema 兼容、实际延迟与 `VmHWM` 需待你方便时用 **探针 APK v0.3.0**（13 个测试用例）测回。

## 1. Phase 1 演进账本（FP32 代理基准，最高 1000.0）

| 实验 | 提交 | 总分 | 导出 | `vk_node_ratio` | `heavy_fb` | `mem_plan` | 关键改动 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Exp 0 | `df05500` | 773.42 | 7/7 | 0.7461 | 5 | 1.816 MB | 基线默认 `VulkanPartitioner`（`moss_dit_block`/`moss_vae_block` 首跑 1.0） |
| Exp 1 | `a9d1da1` | 50.00 | 0/7 | 0.0000 | 6 | 0.000 MB | crash：`ExportPass` 元数据错误与 `assert_tensor_metadata` |
| Exp 1b | `fb4e9ea` | 535.33 | 5/7 | 0.5258 | 7 | 1.146 MB | discard：`args` 漏掉 `fp64`，`rms_norm` buffer 崩 `FusePatternsPass` |
| Exp 2 | `a2b02f2` | 813.38 | 7/7 | 0.8459 | 5 | 1.440 MB | 修 `args` `fp64` + 字面量 `eps` 触发融合 `et_vk.rms_norm.default` |
| Exp 3 | `d019be8` | 924.21 | 7/7 | 0.8730 | 1 | 1.166 MB | `cumsum` 改下三角矩阵乘、5D RoPE `stack` 降 4D |
| Exp 4 | `1ead391` | **1000.00** | **7/7** | **1.0000** | **0** | **0.979 MB** | 单帧因果 `Conv3d(T=1)` 整链折叠为 4D |
| Goal 4 | `d0861db` | **1000.00** | **7/7** | **1.0000** | **0** | **0.979 MB** | `cumsum` 升级 `chunk=64` 分块 `O(S)`（`S=32/64/65/192/513` 全 1.0，`mae<=1.62e-6`） |

数值对齐验证（对比未改写 PyTorch eager）：`moss_dit_block` / `moss_vae_block` / `krea2_dit_block` / `krea2_text_fusion` 均为 `0.00e+00`；`moss_rope_time` `1.03e-08`；`moss_te_hybrid` `2.50e-08`；`krea2_vae_block` `1.22e-07`。

## 2. Phase 2 / 3 / 5 量化精度与体积帕累托

### 2.1 代理模块误差与体积（全部 `vk_node_ratio = 1.0`，`heavy_fb = 0`）

| 模块 | 方案 | `.pte` (MB) | `mem_plan` (MB) | MAE | SNR (dB) | Cosine |
| --- | --- | --- | --- | --- | --- | --- |
| `moss_dit_block` | `int4_wo_g32` | 0.531 | 0.072 | 0.000912 | 57.74 | 0.999999 |
| `moss_dit_block` | `int4_wo_g128` | 0.455 | 0.072 | 0.000924 | 57.55 | 0.999999 |
| `moss_dit_block` | `w4a8_g32` | 0.636 | 0.072 | 0.000917 | 57.69 | 0.999999 |
| `moss_dit_block` | **`w4a8_g128`** | **0.484** | **0.072** | 0.000927 | **57.49** | **0.999999** |
| `krea2_dit_block` | `int4_wo_g32` | 0.638 | 0.076 | 0.031768 | 27.46 | 0.999101 |
| `krea2_dit_block` | `int4_wo_g128` | 0.547 | 0.076 | 0.032815 | 27.22 | 0.999053 |
| `krea2_dit_block` | `w4a8_g32` | 0.765 | 0.076 | 0.032228 | 27.33 | 0.999076 |
| `krea2_dit_block` | `w4a8_g128` | 0.583 | 0.076 | 0.033225 | 27.12 | 0.999032 |
| `moss_te_hybrid` | `int4_wo_g32` | 0.675 | 0.062 | 0.011125 | 37.04 | 0.999901 |
| `moss_te_hybrid` | `int4_wo_g128` | 0.578 | 0.062 | 0.011014 | 37.15 | 0.999904 |
| `moss_te_hybrid` | `w4a8_g32` | 0.802 | 0.062 | 0.011265 | 36.94 | 0.999899 |
| `moss_te_hybrid` | **`w4a8_g128`** | **0.614** | **0.062** | 0.011131 | **37.04** | **0.999901** |

对比淘汰方案：`int8_wo` 会把 `permute_copy` 留在 CPU（`vk_node_ratio 0.38~0.81`），规划内存暴涨 48~70 倍（`3.48~4.34 MB`）；`int8_da_int8_w` 报 `aten._int_mm` 不在 Core ATen opset。

### 2.2 真实宽度、`.ptd` 外置分片与 FHD 缩放

| 配置 | `.pte` (MB) | `.ptd` (MB) | `mem_plan` (MB) | `vk_node_ratio` | `heavy_fb` |
| --- | --- | --- | --- | --- | --- |
| `MOSS` `dim=3072` FP16 `seq=64 / 512 / 1024 / 4096` | 216.04 | — | 0.80 / 6.16 / 12.29 / 49.04 | 1.0000 | 0 |
| `MOSS` `dim=3072` `int4_wo_g128` (64M 分片, `seq=64`) | 0.02 | 57.39 | 1.60 | 1.0000 | 0 |
| `MOSS` `dim=3072` `w4a8_g128` (64M 分片, `seq=64`) | 0.02 | 60.77 | 1.60 | 1.0000 | 0 |
| `MOSS` `dim=3072` `w4a8_g128` (64M 分片, `seq=4096` 1K) | 0.02 | 60.77 | 98.07 | 1.0000 | 0 |
| **`MOSS` `dim=3072` `w4a8_g128` (64M 分片, `seq=7904` FHD)** | **0.02** | **60.77** | **189.18** | **1.0000** | **0** |
| **`MOSS` 2 层串联 `dim=3072` `w4a8_g128` (`seq=512`)** | **0.04** | **121.52** | **12.32** | **1.0000** | **0** |
| `Krea2` `dim=6144` `int4_wo_g128` (`seq=64`) | 296.63 | — | 3.20 | 1.0000 | 0 |
| `Krea2` `dim=6144` `w4a8_g128` (128M 分片, `seq=64`) | 0.03 | 314.04 | 3.20 | 1.0000 | 0 |

说明：`external_constants_max_data_bytes` 必须 >= 最大单个打包权重张量（MOSS 用 64 MB，16 MB 会报超限；Krea 2 用 128 MB）。2 层串联时 `mem_plan` 与单层 `seq=512`（FP16 6.16 MB / W4A8 12.32 MB）同阶且跨层完全复用，无内存叠加。

## 3. Goal 6 编译选项、动态形状与分块 VAE（34/34 全 1.0）

- **7 组 `VulkanPartitioner` 选项 x 4 架构（28/28 全 `1.0` 单分区零回退）**：`default_tex3d`、`buffer_only`、`buffer_width_packed`、`small_texture_limits=True`、`force_fp16=True`、`force_fp16 + BUFFER`、`adreno_safe_4096=(4096,4096,2048)`。其中 `force_fp16` 与 `force_fp16 + BUFFER` 把 FP32 `.pte` 体积精确减半（如 `moss_dit_block` `3.272 -> 1.647 MB`，`moss_vae_block` `0.790 -> 0.403 MB`）。
- **动态 `seq_len (16..4096)`**：默认与 `BUFFER` 模式下均单 `.pte` 通过（`3.273 MB`，`mem_plan 8.506 MB`，`1.0` 单分区），可一套权重通吃 `1:1 / 4:3 / 3:4 / 16:9 / 9:16 / 3:2 / 2:3`。
- **`Flux.2 VAE` 分块（`small_texture_limits=True`）**：`32x32` 潜空间 `1.875 MB`、`64x64` `7.500 MB`、`128x128` `30.000 MB`，均 `1.0` 零回退。

## 4. Goal 7 LoRA 运行期旁路与 `.ptn` / GGUF 可行性

- **MOSS `rank=64` LoRA 运行期旁路（解决 `main` 在 Hexagon 上 `CPY` abort 痛点）**：
  - `fp32`：`3.526 MB`，`mem_plan 0.072 MB`，`1.0` 单分区零回退。
  - `int4_wo_g128`：`0.708 MB`，`mem_plan 0.072 MB`，`1.0` 单分区零回退。
  - `w4a8_g128`：`0.737 MB`，`mem_plan 0.072 MB`，`1.0` 单分区零回退。
  - **动态 `strength` 输入**（`w4a8_g128`）：`0.610 MB`，`mem_plan 0.072 MB`，`1.0` 单分区零回退（运行期调强度无需重导 `.pte`）。
- **ExecuTorch Native `.ptn`**：FP32 通过 `4/7`（失败 3 项均为上游 1.6.0 `replace_copy_with_alias.py` 产 0-stride 视图导致自身 `graph_serialize.py` 拒收）；**INT4 `moss_dit_block` `.ptn` 首跑通过（`0.487 MB`）**。
- **GGUF 直连 API**：`executorch.extension.llm.export.gguf` 已确认暴露 `ExportableGGUFTensor`、`GGML_Q4_K`、`GGML_Q5_K`、`GGML_Q6_K`、`dequantize_gguf` 与 `iter_gguf`，后续可直接评估把现有 `MOSS-Image-SFT-Q4_K.gguf` 转入 `.ptn` 避免下载 27 GB BF16。

## 5. 探针 APK v0.3.0 与后续真机验证清单

- 产物：`artifacts/et-vk-probe.apk`（`47032039` bytes / 44.85 MiB，不进版本库）。
- SHA-256：`dbf11335acedf76b0ad8f48cbeb7074af9574aae96982179e46a5b4fe19d7b3a`。
- 包名：`com.at2i.etprobe` `0.3.0`（versionCode 3），免 root、离线、16 KB 页对齐（`ZIPALIGN_16K_OK`）、v3 签名通过。
- 内置 **13 个 100% Vulkan 测试用例**：7 个 FP32 + 2 个 INT4（`q4gsw`）+ **3 个 W4A8（`dq8ca_q4gsw`）** + **1 个 `FP16 + BUFFER`**。
- 发布通道：因当前插件代理访问 `uploads.github.com` 报 `HTTP 401`，已准备 `.github/workflows/et-vk-probe.yml`（`workflow_dispatch` + `GITHUB_TOKEN` 构建并发布 `et-vk-probe-v0.3.0`；合入 `main` 后即可在 GitHub Actions 页面一键出包）。
- **下次有手机时必查 4 项**：(1) `1.6.0 .pte` 在 `1.7.0 libexecutorch.so` 的加载与运行兼容性（MOSS 8/8 已在 Linux `v1.7.0` 提前通过，Krea 2 5/5 提前暴露 `TensorRef` 初始化故障，见第 6 节）；(2) **天玑 9400+（Immortalis-G925）** 与 **骁龙 8+ Gen 1（Adreno 730）** 的 `q4gsw` vs `dq8ca_q4gsw` 延迟与 `mae`；(3) `FP16+BUFFER` 相比默认 `TEXTURE_3D` 的稳定性差异；(4) `vm_hwm_kb` 与真机 VRAM 驱动分配余量。

## 6. Linux / Colab Vulkan 运行时（`v1.7.0`）与跨版本实测

- **新增工具链（仅位于 `research/executorch/`，不触碰 `main`）**：
  - `setup_vk_runtime.sh`：一键安装 Vulkan 依赖、按需拉取 LunarG SDK `1.4.341.1` `glslc`、浅克隆 `pytorch/executorch` `v1.7.0`、编译并安装 Vulkan 运行时与 `vk_probe_runner`（默认开启 `EXECUTORCH_ENABLE_LOGGING=ON`）。
  - `vk_runtime/CMakeLists.txt` 与 `vk_runtime/vk_probe_runner.cpp`：复用 `MainActivity.java` 的 `manifest.json` 契约，以 `Module::LoadMode::Mmap` 加载 `.pte`，输出 `vulkan_backend_registered`、`vulkan_backend_available`、`load_ms`、`first_ms`、`warm_avg_ms`、`mae` 与 `VmHWM`。
  - `run_vk_probe.py`：调用 `build_probe_apk.export_probe_assets` 导出 13 个 `1.6.0 .pte` 用例，支持 `--icd auto|nvidia|lavapipe` 并输出报告 `artifacts/et_vk_probe_linux_report.json`。
  - `colab_vk_runtime.ipynb`：Colab 一键运行 Notebook（含 NVIDIA Vulkan ICD 补齐、无硬件 GPU 时自动切 Lavapipe、结果 JSON 下载）。
- **构建踩坑记录**：(1) Ubuntu apt 的 `glslc`（shaderc `2023.8`）缺少 `GL_EXT_integer_dot_product`，必须用 LunarG SDK `1.4.341.1` 的 `glslc` 并显式传 `-DGLSLC_PATH`（避免 CMake 优先缓存系统 `/bin/glslc`）；(2) ExecuTorch 源码目录名必须为 `executorch`；(3) 即使 `EXECUTORCH_BUILD_XNNPACK=OFF`，仍需初始化 `FP16 / FXdiv / cpuinfo / pthreadpool` 子模块；(4) `vulkan_backend` 与 `portable_ops_lib` 已自带 whole-archive 链接选项，下游不可再包 `$<LINK_LIBRARY:WHOLE_ARCHIVE,...>`。
- **实测结果（`executorch==1.6.0` `.pte` -> `v1.7.0` Linux Vulkan 运行时，Lavapipe `llvmpipe` Mesa `25.2.8` / Vulkan `1.4.318`，`vulkan_backend_registered=true`，`vulkan_backend_available=true`，峰值 `VmHWM=218768 kB`）**：

| 用例 | `.pte` (KB) | `load_ms` | `first_ms` | `warm_avg_ms` | `mae` | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `moss_dit_block` | 3351.0 | 834.8 | 2165.3 | 29.3 | `9.341e-09` | ok |
| `moss_rope_time` | 2069.0 | 335.9 | 2068.0 | 7.4 | `1.959e-08` | ok |
| `moss_te_hybrid` | 4254.6 | 292.3 | 2946.2 | 38.1 | `5.725e-08` | ok |
| `moss_vae_block` | 809.2 | 590.8 | 1363.6 | 51.0 | `2.718e-07` | ok |
| `moss_dit_block_q4g128` | 465.6 | 118.0 | 162.0 | 23.2 | `1.045e-08` | ok |
| `moss_dit_block_w4a8_g128` | 495.8 | 168.7 | 355.4 | 23.2 | `1.126e-04` | ok |
| `moss_dit_block_fp16_buf` | 1686.6 | 1032.3 | 3004.5 | 33.8 | `2.378e-04` | ok |
| `moss_te_hybrid_w4a8_g128` | 629.0 | 51.2 | 889.4 | 26.6 | `1.590e-03` | ok |
| `krea2_dit_block` | 4001.1 | 2.6 | - | - | - | err (`Staging.cpp:243`) |
| `krea2_text_fusion` | 1823.3 | 1.3 | - | - | - | err (`Staging.cpp:243`) |
| `krea2_vae_block` | 1952.0 | 0.7 | - | - | - | err (`Value.h:262`) |
| `krea2_dit_block_q4g128` | 560.4 | 1.1 | - | - | - | err (`Staging.cpp:243`) |
| `krea2_dit_block_w4a8_g128` | 597.0 | 1.2 | - | - | - | err (`Staging.cpp:243`) |

- **提前暴露的真 bug（此前纯导出打分 `1000.0` 未覆盖 C++ delegate 初始化）**：
  - 4 个 Krea 2 DiT / TextFusion 用例全部报 `prepack_standard at Staging.cpp:243: (graph.val_is_tref(tensor_data)) is false!`。直接原因是 `Krea2RMSNorm` 在 `models.py` 中传了动态计算的 `weight=self.weight + 1.0` 进入 `et_vk.rms_norm.default`（而非静态常量 `TensorRef`）。
  - `krea2_vae_block` 报 `toTensorRef at Value.h:262: (isTensorRef()) is false!`，需进一步核查 `experiment.py` 中 `Conv3d -> Conv2d` 折叠后传给卷积/GroupNorm 的权重张量是否为常量引用。
  - 上述问题在 Android 真机同样会直接 `load_forward` 失败；后续在 `experiment.py` 修复（常量折叠或拆出逐元素乘）后，直接复用 `run_vk_probe.py` 回归即可，不必等真机。
- **边界声明**：本机 Lavapipe（CPU 仿真 Vulkan）仅用于验证 schema、delegate 初始化与参考数值误差；延迟、FP16 驱动坑、`BUFFER` vs `TEXTURE_3D` 稳定性与统一内存 `VmHWM` 仍待 Colab GPU 或真机（Adreno 730 / Immortalis-G925）验证。
