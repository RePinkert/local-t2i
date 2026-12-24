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

## 5. 探针 APK v0.3.1 与后续真机验证清单

- 包名：`com.at2i.etprobe` `0.3.1`（versionCode 4），免 root、离线、16 KB 页对齐（`zipalign -c -P 16 4`）、v2/v3 签名。
- 内置 **13 个 100% Vulkan 测试用例**：7 个 FP32 + 2 个 INT4（`q4gsw`）+ **3 个 W4A8（`dq8ca_q4gsw`）** + **1 个 `FP16 + BUFFER`**（已包含 Krea 2 常量折叠 `TensorRef` 修复，Linux `v1.7.0` 实测 `13/13 ok`）。
- 发布通道：`.github/workflows/et-vk-probe.yml` 已启用 `autoresearch/executorch-gpu` `push` 触发，自动构建并发布 prerelease `et-vk-probe-v0.3.1`（`et-vk-probe-v0.3.1.apk` + `.sha256`）。
- **真机验证项**：(1) `1.6.0 .pte` 在 `1.7.0 libexecutorch.so` 的加载与运行兼容性（Linux `v1.7.0` 已验证 **13/13 ok**）；(2) **骁龙 8+ Gen 1（Adreno 730）** 与 **天玑 9400+（Immortalis-G925）** 的 `q4gsw` vs `dq8ca_q4gsw` 延迟与 `mae`；(3) `FP16+BUFFER` 相比默认 `TEXTURE_3D` 的稳定性差异；(4) `vm_hwm_kb` 与真机 VRAM 驱动分配余量。

## 6. Linux / Colab Vulkan 运行时（`v1.7.0`）与跨版本实测

- **新增工具链（仅位于 `research/executorch/` 与 `.github/workflows/`，不触碰 `main`）**：
  - `setup_vk_runtime.sh`：安装 Vulkan 依赖、按需拉取 LunarG SDK `1.4.341.1` `glslc`、浅克隆 `pytorch/executorch` `v1.7.0`（目录固定名 `executorch`）、开启 `EXECUTORCH_ENABLE_LOGGING=ON`，打包自包含 `libexecutorch_vulkan_shared_runtime.so`（`RUNPATH=$ORIGIN`）。
  - `vk_runtime/CMakeLists.txt` 与 `vk_runtime/vk_probe_runner.cpp`：复用 `MainActivity.java` 的 `manifest.json` 契约，以 `Module::LoadMode::Mmap` 加载 `.pte`，输出 `vulkan_backend_registered`、`vulkan_backend_available`、`load_ms`、`first_ms`、`warm_avg_ms`、`mae` 与 `VmHWM`。
  - `.github/workflows/et-vk-runtime-linux.yml`：在 `ubuntu-22.04` 预编译并发布 `et-vk-linux-v1.7.0`（`vk-probe-linux-v1.7.0-x86_64.tar.gz` + `probe-assets-1.6.0.tar.gz` + `et_vk_probe_ci_lavapipe.json`）。
  - `colab_vk_runtime.ipynb`：免编译 3 cell 版，直接拉取 Release 包约 30 秒出表并下载 JSON（避免 Colab 编译/重导出断连）。
- **修复前基线（三端复现 8/13）**：devbox（`VmHWM=218768 kB`）、CI `ubuntu-22.04`（`VmHWM=226632 kB`）与 Colab Lavapipe（`VmHWM=194256 kB`）均复现 MOSS `8/8 ok`、Krea 2 `0/5 err`：
  - 4 个 Krea 2 DiT / TextFusion 用例报 `prepack_standard at Staging.cpp:243: (graph.val_is_tref(tensor_data)) is false!`（`Krea2RMSNorm` 传了 `self.weight + 1.0` 动态张量进 `et_vk.rms_norm.default`，而 `RmsNorm.cpp:56` 要求静态 `TensorRef`）。
  - `krea2_vae_block` 报 `toTensorRef at Value.h:262: (isTensorRef()) is false!`（`_fold_t1_conv3d_graph` 传了运行时 `aten.select.int(weight, 2, kt - 1)` 进 `conv2d`）。
- **修复方案（`experiment.py`，通用无模型名分支）**：新增 `_get_const_tensor` 与 `_try_fold_const_scalar_op` 将浮点常量 `add/sub/mul` 标量预计算为 buffer；在 `_fold_t1_conv3d_graph` 中将常量 `conv3d` 权重提前切片为 4D buffer。`eval_harness.py` 维持 `1000.0`（`7/7`、`vk_node_ratio=1.0000`、`heavy_fb=0`），总 `.pte` 由 `17.832 MB` 降至 `16.561 MB`（`krea2_vae_block` `1.952 -> 0.640 MB`）。
- **修复后实测（`executorch==1.6.0` `.pte` -> `v1.7.0` Linux Vulkan 运行时，Lavapipe `1.4.318`，`vulkan_backend_registered=true`，`available=true`，峰值 `VmHWM=223552 kB`，13/13 ok）**：

| 用例 | `.pte` (KB) | `load_ms` | `first_ms` | `warm_avg_ms` | `mae` | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `moss_dit_block` | 3351.0 | 270.9 | 113.1 | 27.9 | `9.341e-09` | ok |
| `moss_rope_time` | 2069.0 | 266.7 | 69.0 | 6.2 | `1.959e-08` | ok |
| `moss_te_hybrid` | 4254.6 | 253.9 | 114.6 | 38.3 | `5.725e-08` | ok |
| `moss_vae_block` | 809.2 | 140.5 | 122.0 | 52.5 | `2.718e-07` | ok |
| `krea2_dit_block` | 3999.3 | 36.1 | 376.1 | 41.9 | `1.640e-07` | ok |
| `krea2_text_fusion` | 1819.8 | 251.6 | 2538.7 | 76.9 | `6.822e-08` | ok |
| `krea2_vae_block` | 655.2 | 21.6 | 151.4 | 38.4 | `1.244e-07` | ok |
| `moss_dit_block_q4g128` | 465.6 | 51.6 | 38.7 | 28.5 | `1.045e-08` | ok |
| `moss_dit_block_w4a8_g128` | 495.8 | 53.5 | 45.1 | 32.7 | `1.126e-04` | ok |
| `moss_dit_block_fp16_buf` | 1686.6 | 422.7 | 141.7 | 43.4 | `2.378e-04` | ok |
| `moss_te_hybrid_w4a8_g128` | 629.0 | 71.5 | 53.6 | 32.9 | `1.590e-03` | ok |
| `krea2_dit_block_q4g128` | 558.5 | 24.6 | 42.1 | 42.7 | `1.639e-07` | ok |
| `krea2_dit_block_w4a8_g128` | 595.1 | 27.0 | 92.1 | 45.3 | `4.878e-03` | ok |

- **边界声明**：本机 Lavapipe（CPU 仿真 Vulkan）仅用于验证 schema、delegate 初始化与参考数值误差；真实着色器编译、FP16 驱动稳定性、延迟与统一内存 `VmHWM` 以真机实测为准（骁龙 8+ Gen 1 首批实测见第 7 节）。

## 7. 骁龙 8+ Gen 1 真机实测（`et-vk-probe-v0.3.2`，`ctx=app`，**13/13 ok**）

- 设备：`OnePlus CPH2417`、`hardware=qcom`、`soc_model=SM8475`（Adreno 730）、Android 15（SDK 35）、`MemTotal=15583572 kB`。
- 内存：`MemAvailable` `6377800 -> 6362564 kB`（差值 `15236 kB` / `14.9 MiB`），峰值 **`VmHWM=249024 kB`（约 `243.2 MiB`）**。
- **结果：`13/13` 全部通过（零 Vulkan / Adreno 着色器、FP16 驱动或 Java 输入故障）**：

| 用例 | `.pte` (KB) | `load_ms` | `first_ms` | `warm_avg_ms` | `warm_min_ms` | `mae` | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `moss_dit_block` | 3351.0 | 11.7 | 347.2 | 2.3 | 2.1 | `8.232e-09` | ok |
| `moss_rope_time` | 2069.0 | 0.2 | 378.2 | 0.8 | 0.7 | `4.944e-08` | ok |
| `moss_te_hybrid` | 4254.6 | 0.3 | 334.0 | 3.8 | 3.7 | `5.678e-08` | ok |
| `moss_vae_block` | 809.2 | 0.2 | 204.1 | 4.1 | 4.0 | `2.306e-07` | ok |
| `krea2_dit_block` | 3999.3 | 0.2 | 49.0 | 3.6 | 3.4 | `1.645e-07` | ok |
| `krea2_text_fusion` | 1819.8 | 0.3 | 176.0 | 4.3 | 4.1 | `6.306e-08` | ok |
| `krea2_vae_block` | 655.2 | 0.2 | 12.9 | 2.1 | 2.0 | `1.270e-07` | ok |
| `moss_dit_block_q4g128` | 465.6 | 0.2 | 78.0 | 3.0 | 2.8 | `8.566e-09` | ok |
| `moss_dit_block_w4a8_g128` | 495.8 | 0.2 | 65.2 | 2.6 | 2.5 | `1.126e-04` | ok |
| `moss_dit_block_fp16_buf` | 1686.6 | 0.2 | 381.8 | 2.1 | 2.1 | `2.308e-04` | ok |
| `moss_te_hybrid_w4a8_g128` | 629.0 | 0.2 | 122.8 | 4.0 | 3.8 | `1.590e-03` | ok |
| `krea2_dit_block_q4g128` | 558.5 | 0.2 | 32.0 | 4.0 | 3.8 | `1.636e-07` | ok |
| `krea2_dit_block_w4a8_g128` | 595.1 | 0.2 | 38.9 | 4.1 | 4.0 | `4.878e-03` | ok |

- **关键结论**：
  - 首轮 `v0.3.1` 为 `9/9` 可运行项全过（4 个 Krea 2 用例因 Java 侧 `Tensor.ones(DType.BOOL)` 失败）；`v0.3.2` 以 `BoolTensor extends Tensor` + direct `ByteBuffer` 修复后，在 Adreno 730 上一次达成 **`13/13 ok`**（`v0.3.2` 仅 `report` 记录更新；`et-vk-probe-v0.3.2.apk` 仍为最终包）。
  - `moss_dit_block_fp16_buf` 在 Adreno 730 上 **零崩溃且最快**（`2.1 ms`，FP32 为 `2.3 ms`）。
  - 小宽度代理（`dim=256`）上，MOSS `w4a8_g128`（`2.6 ms`）快于 `q4g128`（`3.0 ms`），Krea 2 `q4g128`（`4.0 ms`）与 `w4a8_g128`（`4.1 ms`）基本持平；真实宽度（`dim=3072 / 6144`）下带宽主导，仍需真实权重单层基准进一步确认。
  - `mae` 口径说明：`q4g128` / `w4a8_g128` 的探针 `mae` 均对照各自的 TorchAO 量化 eager 参考计算，`w4a8_g128` 的 `1.126e-04`（MOSS）与 `4.878e-03`（Krea 2）源于运行期动态 INT8 激活量化算子与 eager 的舍入差异，在 Adreno 730 / Lavapipe / CI `ubuntu-22.04` 三端完全一致（均低于 `0.01` 阈值）。
  - **仍待后续验证**：(1) **天玑 9400+（Immortalis-G925）** 已完成同包复测（见第 8 节）；(2) 真实宽度（`dim=3072` `60.77 MB/层` `.ptd`）在双平台上的延迟、`FP16 + BUFFER` vs `TEXTURE_3D` 与 VRAM 分配余量；(3) 真实权重（非随机）端到端出图画质与 Krea 2 敏感层混合精度校准。

## 8. 天玑 9400+ 真机实测（`et-vk-probe-v0.3.2`，`ctx=app`，**13/13 ok**）与双平台对照

- 设备：`Xiaomi 25060RK16C`、`hardware=mt6991`、`soc_model=MT6991`（Immortalis-G925）、Android SDK 37、`MemTotal=15652604 kB`。
- 内存：`MemAvailable` `4651948 -> 4569656 kB`（差值 `82292 kB` / `80.4 MiB`），峰值 **`VmHWM=327356 kB`（约 `319.7 MiB`）**（比 SM8475 高约 `76.5 MiB`）。
- **结果：`13/13` 全部通过（零 Vulkan / Mali 着色器、FP16 驱动或 Java 输入故障）**：

| 用例 | MT6991 `load_ms` | MT6991 `first_ms` | MT6991 `warm_avg_ms` | SM8475 `warm_avg_ms` | MT6991 `mae` | SM8475 `mae` | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `moss_dit_block` | 8.1 | 401.7 | 4.7 | 2.3 | `5.441e-09` | `8.232e-09` | ok |
| `moss_rope_time` | 0.5 | 335.3 | 2.2 | 0.8 | `1.121e-06` | `4.944e-08` | ok |
| `moss_te_hybrid` | 0.2 | 320.5 | 5.9 | 3.8 | `5.039e-08` | `5.678e-08` | ok |
| `moss_vae_block` | 0.2 | 231.3 | 5.3 | 4.1 | `2.284e-07` | `2.306e-07` | ok |
| `krea2_dit_block` | 0.1 | 38.4 | 5.7 | 3.6 | `1.552e-07` | `1.645e-07` | ok |
| `krea2_text_fusion` | 0.5 | 257.2 | 5.1 | 4.3 | `6.077e-08` | `6.306e-08` | ok |
| `krea2_vae_block` | 0.3 | 34.3 | 2.4 | 2.1 | `1.273e-07` | `1.270e-07` | ok |
| `moss_dit_block_q4g128` | 0.2 | 110.2 | 6.8 | 3.0 | `6.046e-09` | `8.566e-09` | ok |
| `moss_dit_block_w4a8_g128` | 0.4 | 98.5 | **4.0** | 2.6 | **`5.812e-07`** | `1.126e-04` | ok |
| `moss_dit_block_fp16_buf` | 0.2 | 520.1 | 4.9 | 2.1 | `2.361e-04` | `2.308e-04` | ok |
| `moss_te_hybrid_w4a8_g128` | 0.4 | 130.9 | 5.2 | 4.0 | `8.632e-04` | `1.590e-03` | ok |
| `krea2_dit_block_q4g128` | 0.4 | 25.0 | 10.0 | 4.0 | `1.510e-07` | `1.636e-07` | ok |
| `krea2_dit_block_w4a8_g128` | 0.3 | 19.5 | **5.7** | 4.1 | **`1.362e-07`** | `4.878e-03` | ok |

- **双平台关键发现**：
  - **在 MT6991（Immortalis-G925）上，`w4a8_g128`（`dq8ca_q4gsw`）对 `q4g128`（`q4gsw`）形成碾压级优势**：MOSS `4.0 ms` vs `6.8 ms`（快 **1.70x**，且快于 FP32 `4.7 ms` 和 `fp16_buf` `4.9 ms`）；Krea 2 `5.7 ms` vs `10.0 ms`（快 **1.75x**）。
  - **`w4a8_g128` 在 MT6991 上精度与 SM8475 / Lavapipe 出现显著分叉（均更准）**：`moss_dit_block_w4a8_g128` `5.812e-07`（SM8475/Linux 为 `1.126e-04`，低 ~194 倍）；`krea2_dit_block_w4a8_g128` `1.362e-07`（SM8475/Linux 为 `4.878e-03`，低 ~3.58 万倍）；`moss_te_hybrid_w4a8_g128` `8.632e-04` vs `1.590e-03`。推测与 `libexecutorch.so` 对 GPU 架构 / `immortalis` 扩展特性选取了不同的 `linear_dq8ca_q4gsw` shader 分支有关，待后续核查源码确认。
  - **FP16 + BUFFER 双平台均稳过**：`moss_dit_block_fp16_buf` 在 Adreno 730（`2.1 ms`）与 Immortalis-G925（`4.9 ms`）均无崩溃，精度均为 `2.3e-04`。
  - **禁止外推小宽度延迟**：`dim=256 / seq=32` 下 SM8475 全面快于 MT6991（`0.8~4.3 ms` vs `2.2~10.0 ms`），该尺度受提交与驱动调度开销主导，不可用于推断真实宽度 `dim=3072 / 6144` 的端到端速度。
  - **跨端 `moss_rope_time` 小差异**：MT6991 `mae=1.121e-06`（SM8475 `4.944e-08`），属超越函数编译器舍入差异，影响可忽略。
  - **唯一剩余关键验证**：(1) 真实宽度（`dim=3072` `60.77 MB/层` `.ptd`，`seq=512 / 4096 / 7904`）双平台单层延迟与 VRAM 上限；(2) 真实权重端到端画质与 Krea 2 敏感层混合精度校准。

## 9. 真实权重与社区 `.safetensors` 实测（`Moody Moss Mix V4.1` vs 官方 `SFT BF16`）

- **工具新增**：[safetensors_to_ptd.py](research/executorch/safetensors_to_ptd.py)（支持本地与 HTTP Range 零拷贝解析 `.safetensors` 头部、剥离 `model.diffusion_model.` / `diffusion_model.` 前缀、解析文件级 `_quantization_metadata` 与逐层 `*.comfy_quant` `U8` JSON、拒绝未实现逆旋转的 `int8_convrot`、FP8 `weight_scale` 反量化、`qkv` 拆分、真实层量化误差评估与 `.pte` 骨架 + `.ptd` 槽位重映射热替换）。
- **Civitai `3007871` 可达性与公开镜像**：
  - Civitai `3007871`（`Moody Moss Mix` V7.2：`clean-int8_convrot` `4.74 GiB` / `clean-fp8` `4.73 GiB` / `clean` BF16 `9.47 GiB`）直链下载返回 `HTTP 401: Unauthorized`，需用户 Civitai API Token；未绕过鉴权。
  - 本次改用无需鉴权的公开 Hugging Face 镜像实测：`catlover1937/moody-moss-mix`（`Moody-Moss-Mix-V4.1_00001__clean-fp8.safetensors` `5,082,776,746 B` 与 `clean-int8_convrot` `5,088,901,904 B`）与官方 `Comfy-Org/MOSS-Image`（`moss_image_sft_bf16.safetensors` 与 `moss_image_sft_int8_convrot.safetensors`）。
- **格式与拓扑兼容性审计（42 层 DiT 逐项对齐）**：
  - 剥离 `model.diffusion_model.` 前缀后，`Moody V4.1 FP8` 与官方 `SFT BF16` 零 shape 差异、零多余键，仅缺少可确定性生成的 `rope.bands`（`F32 [16]`）。
  - 单层 `layers.{i}.*` 仅含 8 个张量（无 bias）：`norm1/norm2 [3072]`、`q_norm/k_norm [128]`、融合 `proj.qkv [9216, 3072]`（沿 dim 0 拆为三份 `[3072, 3072]`）、`proj.o [3072, 3072]`、`proj.ffn_up_gate [16384, 3072]`、`proj.ffn_down [3072, 8192]`，与 `MossDiTBlock(dim=3072, ffn_dim=8192, heads=24)` 精确一一对应。
  - **社区量化格式分化**：`FP8` 版本带标量 `BF16 []` `weight_scale`（无旋转，可直接反量化）；而 **官方与 Moody 的 `int8_convrot` 版本均启用 `convrot=true, convrot_groupsize=256`**（Moody 写在 `__metadata__["_quantization_metadata"]["layers"]`，Comfy-Org 写在 168 个逐层 `*.comfy_quant` `U8 [72]` JSON 张量），直接当作线性 INT8 读出会破坏数值，脚本已按元数据显式拦截报错。
  - **FP64 权重偏移核查**：`SFT BF16 -> FP8 E4M3 RTN` 噪声底为 `rel_l2=0.02646`；真实 `SFT BF16 <-> Moody V4.1 FP8` 投影差异为 `0.02715~0.03483`（`cos=0.999395~0.999635`），且两端均为 BF16 的 `norm1.weight` 偏移 `0.00072~0.00165`，证明社区版在 FP8 噪声底之外确有微调/融合偏移。
- **真实权重单层量化 SNR（`dim=3072, ffn_dim=8192, heads=24, seq=32, seed=42`）**：

| 权重层 | 方案 | 整块 SNR (dB) | 整块 Cosine | 整块 MAE | 单投影 `w4a8_g128` 最低/最高 SNR (dB) |
| --- | --- | ---: | ---: | ---: | --- |
| `sft_l0` | `w4a8_g128` / `int4_wo_g128` / `w4a8_g32` | 11.64 / 11.70 / 13.59 | 0.9658 / 0.9662 / 0.9780 | 5.673 / 5.639 / 4.536 | 14.98 (`v`) ~ 19.05 (`o`) |
| `sft_l20` | `w4a8_g128` / `int4_wo_g128` / `w4a8_g32` | 9.22 / 9.27 / 10.96 | 0.9400 / 0.9408 / 0.9598 | 8.939 / 8.885 / 7.351 | 18.45 (`ffn_down`) ~ 19.09 (`o`) |
| `sft_l41` | `w4a8_g128` / `int4_wo_g128` / `w4a8_g32` | 5.61 / 5.62 / 6.38 | 0.8626 / 0.8634 / 0.8842 | 33.308 / 33.049 / 31.098 | 17.60 (`q`) ~ 19.06 (`o`) |
| `moody_v41_l0` | `w4a8_g128` / `int4_wo_g128` / `w4a8_g32` | 11.84 / 11.90 / 13.43 | 0.9670 / 0.9674 / 0.9771 | 5.639 / 5.601 / 4.620 | 14.97 (`v`) ~ 19.03 (`o`) |
| `moody_v41_l20` | `w4a8_g128` / `int4_wo_g128` / `w4a8_g32` | 9.56 / 9.62 / 10.68 | 0.9445 / 0.9452 / 0.9571 | 8.651 / 8.589 / 7.608 | 18.42 (`ffn_down`) ~ 19.05 (`o`) |
| `moody_v41_l41` | `w4a8_g128` / `int4_wo_g128` / `w4a8_g32` | 5.21 / 5.52 / 6.60 | 0.8486 / 0.8588 / 0.8894 | 34.340 / 33.313 / 29.890 | 17.62 (`q`) ~ 19.05 (`o`) |

- **真实权重离群值与旋转诊断（推翻代理 `57.49 dB` 的乐观结论）**：
  - 此前随机权重代理报告 MOSS `w4a8_g128` 达 `57.49 dB`，而真实 MOSS 存在极强重尾离群值：`sft_l0 proj.ffn_down` `max/rms=103.41`（`max/mean=132.23`）、`sft_l41 proj.ffn_up_gate` `max/rms=112.72`（`max/mean=157.87`）、`sft_l41 norm1.weight` `rms=3.49 / max=12.75`。
  - 社区 `FP8 -> INT4` 二次量化与官方 `BF16 -> INT4` 在单投影上仅差 **`0.00~0.06 dB`**，且 `w4a8_g128` 与 `int4_wo_g128` 整块仅差 `0.01~0.31 dB`，表明瓶颈在 **4-bit 权重 RTN 与离群值**（非 FP8 噪声底，也非动态 INT8 激活量化）。
  - 离线 Hadamard-256 分组旋转验证：把 `max/rms` 从 `41.62~112.72` 压至 `8.17~11.16`（降 `4~11` 倍），各投影 `w4a8_g128` 全部收敛至 **`19.03~19.14 dB`**；作为对照，`int8_g128` 单投影可达 **`42.23~43.34 dB`**（高出约 `24 dB`）。
  - **口径提醒**：整块测试仍使用 `x, rope, mod ~ N(0, 1)` 随机输入（L41 `norm1` `rms=3.49` 会放大输出至 `mean_abs=21.9~26.2`），真实扩散激活分布下的全 42 层误差与出图质量需进一步端到端验证。
- **`.pte` 骨架 + `.ptd` 热替换验证（`v1.7.0` Vulkan Lavapipe，`ctx=shell`，单分区零回退）**：

| 方案 | `.pte` (B) | `.ptd` (B) | 槽位数 | 朴素替换 | 重映射替换 vs 自身参考 `mae` | 重映射替换 vs `sft_l0` `mae`（eager 基准） | 峰值 `VmHWM` |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `w4a8_g128` (`sft_l0` / `moody_l0`) | 24,368 | 63,730,048 | 25 | `err`（仅 3/25 键重合） | `0.685` / `0.671`（占 `mean_abs` `3.1%`） | `4.806`（`4.833`） | 188,316 kB |
| `w4a8_g128` (`moody_l20`) | 24,368 | 63,730,048 | 25 | `err`（仅 3/25 键重合） | `1.109`（占 `mean_abs` `4.2%`） | `34.310`（`34.327`） | 188,316 kB |
| `int4_wo_g128` (`sft_l0` / `moody_l0`) | 20,784 | 60,190,336 | 19 | `err`（仅 3/19 键重合） | **`4.889e-05` / `4.811e-05`** | **`4.756468`（`4.756468`）** | 169,460 kB |

- **关键工程发现**：
  - **ExecuTorch `VkGraphBuilder` 默认用张量字节的 SHA-256 作为 `named_key`**，导致不同权重或不同层朴素替换 `.ptd` 必然在 `VulkanBackend.cpp:324` 报 `Error::Internal (1)`（仅 3 个 4B 标量常量重合）。
  - **槽位重映射热替换已跑通且比特级对齐**：按 `VkGraphBuilder` 初始遍历顺序（过滤 `merge_named_data_store` 阶段按哈希排序的重复写入）将目标层 `.ptd` 写入参考 `.pte` 的 `named_key`，同一 `20.8~24.4 KB` `.pte` 即可通吃 `SFT L0`、`Moody V4.1 L0` 与 `Moody V4.1 L20` 无需重编译。
  - **定位 `w4a8_g128` 误差来源**：相同热替换流程下，`int4_wo_g128` 误差仅 `4.8e-05`（对比 `sft_l0` 与 eager 差异 6 位小数一致），而 `w4a8_g128` 在 Lavapipe 达 `0.671~1.109`（`3.1%~4.2%` 相对 `mean_abs`），证实来自 `linear_dq8ca_q4gsw` 动态 INT8 激活量化 kernel 舍入分叉（与第 8 节 SM8475 比 MT6991 粗 `194~35800` 倍同源）。真机需在双平台实测真实宽度 `w4a8_g128` vs `int4_wo_g128` 精度与延迟后再定默认方案。
- **未验证边界**：(1) Civitai `V7.2` 直链尚未拉取（需 API Token）；(2) `int8_convrot`（`groupsize=256`）逆旋转加载与运行期激活旋转融合尚未实现；(3) 真实权重 `proj.qkv`（`q,k,v`）与 `ffn_up_gate`（`hidden,gate`）切分顺序待接入全 42 层端到端出图时对照官方 MOSS 参考校验；(4) 双平台真机尚未实测真实宽度 `dim=3072` 的 `.pte` + `.ptd` 延迟、误差与 VRAM。

## 10. Hugging Face 社区生态 23 模型兼容性普查与 7 模型实测矩阵

- **背景与镜像发现**：因 Civitai 直链返回 `401`，在 Hugging Face 普查了 **23 个**公开社区 `.safetensors` 文件（14 个 MOSS-Image 模型/LoRA + 9 个 Krea 2 模型），并在 **`hujuying/Moody_Moss_Image`** 找到免鉴权的 **`Moody-Moss-Mix-V7.2_00001__clean-int8_convrot.safetensors`**（`4.74 GiB`，Civitai `3007871` 同款 V7.2）。
- **23 模型头部审计暴露的真实格式分化**：
  - **MOSS 键前缀（3 类）**：`""`（Comfy-Org / Unsloth / Toxicdog / Hinablue R4）、`"model.diffusion_model."`（Moody V4.1/V7.2 / Hinablue R4A / Langzaigg AIO）、`"diffusion_model."`（Lodestones/Thedeoxen LoRA）。
  - **MOSS 注意力布局（2 类）**：融合 `proj.qkv [9216, 3072]`（`Comfy-Org` / `Moody` / `Hinablue`）与拆分 `proj.q/k/v [3072, 3072]`（`Unsloth` / `Toxicdog` / `Langzaigg`）。
  - **MOSS 量化与打包形态（6 类）**：纯 BF16（`hinablue_r4_bf16`）、文件级 `_quantization_metadata` `int8_convrot`（`moody_v72` / `toxicdog`）、逐层 `*.comfy_quant` `U8 [72]` `int8_convrot`（`Comfy-Org` / `hinablue_r4a` / `langzaigg`）、`TorchAO` 序列化 `_weight_qdata/_weight_scale/_weight_zero_point`（`unsloth` `Float8Tensor` 与 `Int8Tensor`）、`14.43 GiB` AIO 整合包（`langzaigg_anime_turbo`，含 `vae:251 + model:967 + text_encoders:1409` 张量）、Diffusers 分片（`OpenMOSS-Team` 3 片 BF16，`lodestones` DMD 4 片 FP32）。
  - **MOSS LoRA 命名分裂（3 类）**：`lodestones_dmd_lora`（`diffusion_model.*`, `lora_down/up` + `alpha`, F32, `rank=128`, 融合 `qkv`）、`hinablue_lora`（Kohya `lora_unet_layers_*`, `lora_down/up` + `alpha`, BF16, `rank=64`）、`thedeoxen_lora`（`diffusion_model.*`, PEFT `lora_A/B`, 无 `alpha`, BF16, `rank=64`, 拆分 `q/k/v`）。
  - **Krea 2 真实架构修正与 6 种格式**：`Comfy-Org/Krea-2` `krea2_turbo_bf16.safetensors` 实测为 `28` 层（`blocks.0..27`）、`hidden_size=6144`、`num_heads=48`、`num_kv_heads=12`、**真实 `intermediate_size=16384`**（非第 0/2 节假设的 `24576`），单层 `434.16M` 参数（总计 `12.16B`，BF16 全包 `24.48 GiB`），估算 4-bit（`0.55 B/param`）约 **`228 MiB/层` / `6.23 GiB`**（比此前 `8.79 GB` 估算少约 `2.56 GiB`）。此外 Krea 2 社区同时存在 `bf16`、无 `weight_scale` 的 `fp8`、`fp8_scaled`、`int8_convrot`、`mxfp8`（`F8_E4M3` + `U8` 块缩放）、`nvfp4`（`U8` 打包 + `F8_E4M3` 缩放 + `F32` `weight_scale_2`），以及 `unsloth` 的 Diffusers `transformer_blocks.*` `_weight_qdata`。
- **精确 `ConvRot` 逆旋转验证与 Unsloth 无标记陷阱**：
  - 按 `comfy-kitchen` 规范实现**正则 Hadamard**（非 Sylvester）逆旋转（`h4=[[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]` Kronecker 幂除以 `sqrt(gs)`），在 `sft_l0` `proj.qkv`/`proj.q` 上对照官方 `SFT BF16` 核验：
    - `comfy_sft_int8_convrot`：未旋转 `rel_l2=1.36920`，Sylvester 逆旋转 `1.41140`，**正则 Hadamard-256 精确还原至 `0.00855`**。
    - `moody_v72_int8_convrot`：未旋转 `1.36940`，Sylvester `1.41160`，**正则逆旋转还原至 `0.02773`**。
    - **高危元数据陷阱（`unsloth/MOSS-Image-SFT-FP8`）**：`MOSS-Image-SFT-INT8-ConvRot.safetensors`（`raw=1.36951` -> **正则逆旋转 `0.00869`**）与未旋转版 `MOSS-Image-SFT-INT8.safetensors`（`raw=0.01192` -> 逆旋转 `1.36953`）**头部 `__metadata__` 完全一致、均无 `convrot` 标记**。生产导入器不可仅靠元数据判断，[safetensors_to_ptd.py](research/executorch/safetensors_to_ptd.py) 已对文件名含 `convrot` 但缺少标记的 `TorchAO Int8Tensor` 显式报错拦截。
- **7 社区模型统一 `sft_l0.pte`（`20,784 B`）兼容性与 `.ptd` 热替换实测（`int4_wo_g128`，`v1.7.0` Lavapipe，`ctx=shell`，`15/15 ok`，峰值 `VmHWM=169,164 kB`）**：

| 模型（L0） | 格式与布局 | vs SFT 投影 `rel_l2` | `w4a8_g128` 整块 SNR / cos | `int4_wo_g128` 整块 SNR | 槽位重合 | 热替换 vs 自身参考 `mae` | 热替换 vs SFT `mae`（eager） |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `moody_v72_l0` | 融合 QKV / 文件级 `int8_convrot` | `0.0232~0.0312` | `11.87 dB` / `0.9678` | `11.93 dB` | `3/19` | `4.891e-05` | `4.0240`（`4.0240`） |
| `toxicdog_turbo_l0` | 拆分 QKV / 文件级 `int8_convrot` | `0.0085~0.0094` | `11.89 dB` / `0.9678` | `11.93 dB` | `7/19` | `4.833e-05` | `2.5678`（`2.5678`） |
| `hinablue_r4_bf16_l0` | 融合 QKV / `BF16` | `0.0054~0.0090` | `11.78 dB` / `0.9670` | `11.84 dB` | `5/19` | `4.866e-05` | `1.9054`（`1.9054`） |
| `hinablue_r4a_l0` | 融合 QKV / `comfy_quant int8_convrot` | `0.0124~0.0177` | `11.70 dB` / `0.9664` | `11.76 dB` | `5/19` | `4.857e-05` | `3.1037`（`3.1037`） |
| `unsloth_fp8_l0` | 拆分 QKV / TorchAO `Float8Tensor` | `0.0262~0.0265` | `11.84 dB` / `0.9671` | `11.89 dB` | `7/19` | `4.791e-05` | `4.3968`（`4.3968`） |
| `unsloth_int8_cr_l0` | 拆分 QKV / 无标记 TorchAO `Int8+CR` | `0.0086~0.0096` | `11.76 dB` / `0.9668` | `11.81 dB` | `7/19` | `4.788e-05` | `2.4959`（`2.4959`） |
| `langzaigg_anime_l0` | 拆分 QKV / `14.43 GiB` AIO `int8_convrot` | `0.0116~0.0215` | `11.72 dB` / `0.9666` | `11.77 dB` | `7/19` | `4.832e-05` | `3.1152`（`3.1152`） |

- **结论与剩余边界**：
  - 全部 7 个社区模型的 `w4a8_g128` 整块 L0 SNR 均稳定落在 `11.70~11.89 dB`（官方 `SFT BF16` `11.64 dB`），单投影均在 `14.97~19.06 dB`，`ffn_down` 离群峰值均在 `max/rms=103.38~103.77`；同一份 `20,784 B` `.pte` 通过槽位重映射热替换通吃 7 套社区权重（`mae = 4.79e-05~4.89e-05`），证明 **`.safetensors` 社区版本差异可完全收敛到导入转换层，无需为每个微调/量化包重导 `.pte`**。
  - **仍未实现/未验证**：(1) Krea 2 真实 `blocks.*` / `transformer_blocks.*` 与 `mxfp8` / `nvfp4` / 无缩放 `fp8` 权重转换尚未接入；(2) Diffusers 多分片（`OpenMOSS-Team` / `lodestones`）跨分片索引读取尚未实现；(3) 3 类 MOSS LoRA 合并与动态旁路尚未接入；(4) 全 42 层端到端出图与 SM8475 / MT6991 真机真实宽度 `dim=3072` 基准仍待推进。

## 11. 真实权重端到端 MOSS-Image Vulkan 分片包与并存应用 `com.at2i.node.vk`

- **PyTorch 独立参考出图与量化画质验证（`256x256`, `steps=12`, `cfg=3.0`, `seed=42`, `uncond_skip=(22,)`）**：
  - 权重：`OpenMOSS-Team/MOSS-Image-SFT` `tokenizer.json`（`19,989,325 B`）、`Comfy-Org/MOSS-Image` `qwen3.5_9b_int8_convrot.safetensors`（`9,748,121,532 B`）、`moss_image_sft_bf16.safetensors`（`10,164,655,808 B`）、`flux2-vae_small.safetensors`（`249,521,340 B`）。
  - **FP32 基准**（`moss_e2e_ref.py`，`mmap` 零拷贝单块复用 + 同层连跑 `cond`/`uncond`，单步由 `242.3s` 降至 `30.0s`）：`elapsed=384.7s`，`min=0, max=255, mean=130.15, std=83.91`，人工目检为清晰橘猫窗台图。
  - **量化修正**：实查 `torchao` `IntxWeightOnlyConfig(int4, PerGroup(128))` 为对称量化（`zp_abs_max=0`），真实权重单投影 SNR 为 `L0 proj.o: 19.10 dB`、`L20 ffn_down: 18.51 dB`、`L41 ffn_down: 17.76 dB`（§9 中 `5.6 dB` 崩塌源自 `w4a8` 激活量化）。
  - **`fq_int4_g128` 12 步实图**：`mean=126.54, std=89.03`，相对 FP32 `mae_255=26.093, psnr_db=16.13`（构图微移但锐利无伪影）；叠用纯 Vulkan INT4 `qwen3.5_9b` 嵌入后相对 `fq_int4_g128` `mae_255=16.268, psnr_db=19.81`，`min=0, max=255, mean=133.39, std=91.69`，目检仍为完整连贯橘猫（鼻周可见轻微雀斑颗粒，后续可增补 `int8_wo_g128` TE 档位）。
- **Android 1.7.0 AAR 无 `.ptd` 接口下的分片内联 `.pte` 模型包（`export_moss_vk.py`，总计 `6.99 GiB`）**：
  - 全量 `15` 个 `.pte` 分片均满足 **`parts=1`, `outside=[]`（零回退）** 且单个文件 `<= 632 MB`：
    - `qwen35_embed.bin`（`970.95 MB`，I8 + row scale + `convrot_gs=256`，CPU 随机读行）
    - `qwen35_c0..c7.pte`（8 片×4 层 = 24 GDN + 8 Attn，末片含 `final_norm`，每片 `441.45~441.47 MB`）
    - `moss_stem.pte`（`169.13 MB`）、`moss_c0..c1/c3..c4.pte`（`631.61/631.61/631.61/459.35 MB`）、`moss_c2.pte`（L22 独立 `57.42 MB`, `skip_on_uncond=true`）、`moss_head.pte`（`1.52 MB`）
    - `flux2_vae_t256_fp16.pte`（`53.38 MB`, `force_fp16=True`, `small_texture_limits=True`）+ `vae_bn.bin`（`1024 B`）+ `tokenizer.json`（`20 MB`）
  - **关键修复**：`Qwen35AttnLayer` 改为返回 2D `[S, rot_dim]` RoPE 并在 `[B, S, H, D]` 布局调用 `qwen35_apply_rope` 后再转置，对齐 `rope_hf.py` 与 `RotaryEmbedding.cpp:155` 断言。
- **Linux `v1.7.0` Vulkan Lavapipe 数值与内存核验（`vk_e2e_serve`，`ctx=shell`）**：
  - `qwen35_c0..c7` 全 32 层流式跑完（`pos`+`neg`）：峰值 `VmHWM=600,744 kB`（`586.7 MiB`，无泄漏），`qwen35_c0` 相对 `torchao` `mae=1.285e-06`，全 32 层相对 `int8_convrot` 参考 `POS cos=0.9508 (rms 2.0058 vs 2.0102)`、`NEG cos=0.9123 (rms 1.9716 vs 1.9819)`。
  - `moss_stem` `o0/o1/o2 mae = 4.672e-06 / 8.907e-08 / 3.988e-08`、`moss_head mae=2.412e-06`、`moss_c2`（含 `BoolTensor` 右填充掩码）`mae=8.887e-05`。
  - 42 层 DiT + Stem + Head 常驻加载并执行完整 CFG 第 1 步（`skip_on_uncond=true` 跳过 L22）：峰值 **`VmHWM=3,269,792 kB`（`3.12 GiB`）**（加载后 `2,844,644 kB`），第 1 步 `rms=0.9841`（FP32 `0.9844` / `torchao` `0.9842`）；因 Lavapipe 软件光栅化单步耗时 `432.8s`，未在 Lavapipe 上跑满 12 步。
  - `flux2_vae_t256_fp16.pte` 解码真实橘猫 `latent`：相对 PyTorch **`mae_255=0.207`, `psnr_db=54.92 dB`**。
- **并存 Android 文生图应用 `com.at2i.node.vk`（`research/executorch/t2i_apk/` + `.github/workflows/at2i-vk-apk.yml`）**：
  - 独立包名、端口 `8084` / UDP `4715`、`CPU_ALLOWED=false`、`LOAD_MODE_MMAP`、零 Gradle、16 KB 对齐、v2/v3 签名，不改动 `main` 与 `v3.0.0` `com.at2i.node`。
  - 纯 Java 组件已对照 Python 实测：`ByteLevelBpe` `6/6` 一致（`1.73s` 加载官方 `tokenizer.json`）、`HadConvRot.lookupEmbedRows` 误差 `1.788e-07`（padding 区 `0.0`）、`MossScheduler` 12 步 schedule 逐点一致、4D RoPE 误差 `4.619e-07`。
  - **仍待真机实测**：`com.at2i.node.vk` APK 推送 `6.99 GiB` 模型包后的 SM8475 / MT6991 端到端出图速度、12 步稳定性、温度与 `ctx=app` 峰值 `VmHWM` 尚未验证。

## 12. at2i-vk v0.5.0 本地 Safetensors 预编译引擎与 UI/架构重整

- **问题根因与重整目标**：`v0.4.1` 存在四类核心体验缺陷：(1) 导入本地文件无效；(2) Scoped Storage 阻止用户把权重拷入 `Android/data/`；(3) 点击下载前强制要求用户先导入 `vk_manifest.json`；(4) UI 与 `main` `v3.0.0` 设计系统不一致。`v0.5.0`（分支 `feat/at2i-vk-v0.5`，不动 `main`）引入类似“着色器预编译”的端侧零拷贝预编译引擎，直接复用社区 MOSS `.safetensors`，同时兼顾骁龙 8+ Gen 1（`SM8475` / Adreno 730）与天玑 9400+（`MT6991` / Immortalis-G925）。
- **1K 分辨率 `DispatchGrid.cpp:405` 根因修复与分档模板**：
  - 实测 `ffn_raw`（`seq=4224`, `[1, 4224, 16384]`）在 Lavapipe `v1.7.0` 正常通过；真正触发 `DispatchGrid.cpp:405` 的是 `q_norm`/`k_norm`（`et_vk.rms_norm.default` 在 `[1, 4224, 24, 128]` 上派发 `4224 * 24 = 101,376 > maxComputeWorkGroupCount[0]=65,535`）。
  - 改为 Q 分块注意力 + 头部 `rms_norm` 分块（`max_rows=2112`，`50,688 <= 65,535`）后三档全部在 Lavapipe `v1.7.0` 达成 `parts=1, outside=[], rc=0`：`t512`（`seq=1152, qc=256`, `mae=7.53e-08`）、`t768`（`seq=2432, qc=256`, `mae=1.81e-08`）、`t1024`（`seq=4224, qc=192`, `mae=1.85e-08`）。
  - [export_vk_templates.py](research/executorch/export_vk_templates.py) 导出全部 **26 个** `.at2t.gz` 稀疏模板及 `templates_index.json`（覆盖 `flux2_vae_t256_fp16`、`moss_head_dyn_fp32`、`moss_stem_dyn_{int4_wo_g128,w4a8_g128}`、`qwen35_c4{,_last}_{int4_wo_g128,w4a8_g128}` 及 `moss_c{1,8,11}_t{512,768,1024}_{int4_wo_g128,w4a8_g128}`），全部满足 `parts=1, outside=[]`；总压缩体积仅 **`2,356,507 B`（`2.25 MiB`）**（`flux2_vae_t256_fp16`: `24 KB`；`moss_head_dyn_fp32`: `1.8 KB`；`moss_c11_t1024_int4_wo_g128`: `632.54 MB -> 0.26 MB`；`moss_c11_t1024_w4a8_g128`: `669.71 MB -> 0.28 MB`）。
  - `.pte` FlatBuffer 头部中仅有的非权重差分字节为 `uint32(64) + 64` 位小写十六进制 `named_key` 字符串（`flux2_vae_t256_fp16` 中共 `16,704 B` / `1,392` 段），经限制性掩码剔除后已在 Lavapipe `v1.7.0` 实测可正常加载执行。
- **端侧 C++17/NEON 预编译器（`libat2i_compiler.so`）与 Lavapipe `v1.7.0` 全矩阵实测（`ctx=shell`）**：
  - `jni/at2i_compiler_core.{hpp,cpp}` 通过 Android SAF `ParcelFileDescriptor` + `pread(fd, ...)` 零拷贝读取外部 `.safetensors`，内置 SHA-256、多格式识别（BF16 / FP16 / FP32 / FP8+`weight_scale` / 文件级与逐层 `comfy_quant` `int8_convrot` / TorchAO `Int8Tensor`+无标记风险拦截 / 融合与拆分 QKV / 三种前缀 / AIO 整合包，明确拒绝 `.gguf` 与 LoRA）、NEON 正则 Hadamard-256 逆旋转、`int4_wo_g128`（`q4gsw`）与 `w4a8_g128`（`dq8ca_q4gsw`）量化打包、分档 `repack`（切换分辨率无需重读源权重），并限制 `force_convrot` 仅作用于 `I8`/`F8_E4M3`/`F8_E5M2` 张量。
  - 编译产出 `libat2i_compiler.so`（`224,376 B`），`llvm-readelf -lW` 确认全部 4 个 `LOAD` 段对齐 `0x4000`（16 KB）。
  - C++ 逆 ConvRot 对照 PyTorch 矩阵乘参考：`max_diff=3.576e-07`, `mae=1.688e-08`；因浮点累加顺序差异使约 `0.19%` 半整数边界 INT4 权重翻转 `±1`（`q4_scales max_diff=4.47e-08`）。

| 实编验证项（经 `test_at2i_compiler` + `vk_probe_runner`） | 结果 | 关键数值（Lavapipe `v1.7.0`） |
| --- | --- | --- |
| `flux2_vae_t256_fp16` + `compile-vae-bn` | ok | `mae=1.629e-03`（相对 FP32 eager，`force_fp16` 精度） |
| `moss_head_dyn_fp32`（`hw=256 / 1024`） | ok | `mae=3.360e-06 / 3.394e-06` |
| `moss_stem_dyn_int4_wo_g128`（`16x16 / 36x28`, `force_convrot=1`） | ok | `mae=5.588e-06 / 5.588e-06`（BF16/F32 2D 未被误旋转） |
| `moss_c1_t512_int4_wo_g128`（`bf16_fused` / `fp8_split` / `file_meta_int8_cr` / `comfy_quant_int8_cr` / `torchao_int8_unmarked_cr` / `aio`） | ok | 6 种格式全部 `mae=7.370e-05 ~ 7.417e-05` |
| `moss_c1_t512_w4a8_g128` | ok | 与 PyTorch 直出 22 槽位零字节差异；对 eager `int4_wo_g128` `mae=7.370e-05`，对 eager `w4a8` 与直出均为 `0.6636839345859239` |
| `dit_repack_t512_to_t768`（`c1`） | ok | `mae=7.180e-05` |
| `qwen35_c4_int4_wo_g128` | ok | 与 PyTorch 直出 78 槽位零字节差异（`mae_dir == mae_cmp == 0.39704293844184235`，系 4 层随机权重幅值放大） |
| `qwen35_c4_last_w4a8_g128` | ok | 与 PyTorch 直出 104 槽位零字节差异（`mae_dir=0.0002855356`, `mae_cmp=0.0002855357`） |
| `compile-embed`（`I8 convrot gs=256` / `BF16->I8 gs=0` / `TorchAO Int8Tensor`） | ok | 头部、scale 与字节布局精确一致 |
| `moss_c11_t512 -> t1024` repack 加载验证 | ok | `load_forward=Ok`, `load_ms=1138.9` |

- **双 SoC 内核、官方清单、UI 与安全加固**：
  - 内核策略：默认 `int4_wo_g128`（`q4gsw`，骁龙 8+ Gen 1 / Adreno 730 与通用回退），可选 `w4a8_g128`（`dq8ca_q4gsw`，天玑 9400+ / MT6991 极速候选）。
  - 内置 `assets/vk_official_manifest.json`（含 4 项官方组件固定大小与 SHA-256），支持 6 跳重定向断点续传（保留 `Range`）、单组件磁盘空间校验及边下边编边清源缓存。
  - 重写 `assets/ui/index.html` 并对齐 `main` `v3.0.0` 设计规范（全部 17 条设计规则通过，移除 `vk_manifest.json` 与 `/Android/data/` 操作门槛，增加目录扫描、多选导入、无标记 ConvRot 确认弹窗、着色器预编译进度与 `recoveryCard`）；修复 `16:9`/`9:16` 1K 档宽高钳位（`1024 -> 2048`）。
  - 安全与稳定性：默认仅绑 `127.0.0.1`（`8084..8094` 自动回退）、移除通配 CORS、32 位十六进制 `X-AT2I-Token` 会话鉴权、`safeName`+`getCanonicalPath()` 路径防穿越、JS Bridge 全量 `runOnUiThread`、`releaseTokenizer()`、`MethodMetadata.getBackends()` 运行时强校验 `CPU_ALLOWED=false`、`PictureCheck.looksWrong` 坏图检测、步前 512 MB 双击低内存保护。
- **APK 构建验证与待办**：
  - `python3 research/executorch/build_t2i_apk.py` 构建生成 `artifacts/at2i-vk.apk`（`26,352,858 B` / `25.13 MiB`，`versionName="0.5.0"`, `versionCode="3"`），`zipalign -c -P 16 4` 通过，`apksigner verify --verbose` 返回 `Verifies`（`v1=false`, `v3=true`）。
  - `.github/workflows/at2i-vk-apk.yml` 已改为接入 NDK `28.2.13676358` 并仅在 `workflow_dispatch` 显式传入 `publish_release=true` 时发布 prerelease。
  - **仍待真机实测**：骁龙 8+ Gen 1（SM8475）与天玑 9400+（MT6991）上 SAF 选文件/目录扫描、端侧预编译耗时、`int4_wo_g128` vs `w4a8_g128` 实测速度、画质、温度及 `ctx=app` 峰值 `VmHWM` 尚未在真机采集。
