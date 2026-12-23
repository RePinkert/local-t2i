# ExecuTorch 广谱 ARM GPU 自动研究阶段记录

分支：`autoresearch/executorch-gpu`（基线 `main` @ `6b5dbb7`，`main` 未改动）
目标真机：天玑 9400+（Immortalis-G925 MC12）/ 骁龙 8+ Gen 1（Adreno 730）
工具链：`executorch==1.6.0`、`torch==2.15.0`、`torchao==0.18.0`、Lavapipe Vulkan 1.4.318（云端 CPU 仿真）
探针 APK 依赖：`org.pytorch:executorch-android-vulkan:1.7.0`（已核实 `arm64-v8a/libexecutorch.so` 内置 `VulkanBackend`、`et_vk.{rms_norm,sdpa,swiglu,linear_q4gsw,linear_dq8ca_q4gsw,linear_q8csw}`、`aten.{native_group_norm,convolution}`、`VK_KHR_shader_float16_int8`、`VK_EXT_subgroup_size_control` 与 `immortalis` 架构检测）

## 1. 模型真实架构摸底（官方 Hugging Face config 与源码）

- **MOSS-Image**（`OpenMOSS-Team/MOSS-Image-SFT`，同架构覆盖 Base/SFT/社区微调）：
  - DiT：42 层单流 Transformer，`dim=3072`、`ffn_dim=8192`、`num_heads=24`、`head_dim=128`、4D RoPE、共享 6 路 AdaLN、SiTU-GLU 门控前馈。原版时间步嵌入含 `float64` 正余弦与动态文本长度 `mask[i].bool()`。
  - Text Encoder（`Qwen3_5Model`）：32 层混合架构，每 4 层中有 3 层为 `linear_attention`（depthwise `conv1d` k=4 + Gated DeltaNet 递推），每第 4 层为 `full_attention`（`attn_output_gate=true`、`head_dim=256`、`GQA 16:4`、部分 RoPE 0.25）。
  - VAE（`AutoencoderKLFlux2`）：`decoder_block_out_channels=[96,192,384,384]`、GroupNorm(32)、SiLU、mid-block attention、nearest upsample。
- **Krea 2**（`CalamitousFelicitousness/Krea-2-Turbo-Diffusers`，同架构覆盖 Base/Turbo/社区微调）：
  - DiT：28 层单流 Transformer，12.9B，`features=6144`、`heads=48`、`kvheads=12`（4:1 GQA）、零中心 `Krea2RMSNorm`（`weight + 1.0`）、QK-Norm、learned sigmoid 输出门控、3 轴 RoPE（`repeat_interleave_real=True`）、12 层文本融合模块（`Krea2TextFusion`）。
  - Text Encoder（`Qwen3VLModel`）：36 层纯 GQA（32:8），`hidden=2560`。
  - VAE（`AutoencoderKLQwenImage`）：含因果 `Conv3d`（5D 张量 `[B, C, T, H, W]`，文生图场景下 `T=1`）。

## 2. Phase 1 实验账本（FP32 代理基准，最高 1000.0）

| 提交 | 总分 | 导出通过 | `vk_node_ratio` | `heavy_fb` | `.pte` (MB) | `mem_plan` (MB) | 状态 | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `df05500` | 773.42 | 7/7 | 0.7461 | 5 | 17.843 | 1.816 | keep | Exp 0 基线：默认 `VulkanPartitioner` (FP32) |
| `a9d1da1` | 50.00 | 0/7 | 0.0000 | 6 | 0.000 | 0.000 | crash | Exp 1：`ExportPass` 元数据错误与 `assert_tensor_metadata` |
| `fb4e9ea` | 535.33 | 5/7 | 0.5258 | 7 | 12.140 | 1.146 | discard | Exp 1b：`args` 漏掉 `float64`，`rms_norm` buffer 触发 `FusePatternsPass` 崩溃 |
| `a2b02f2` | 813.38 | 7/7 | 0.8459 | 5 | 17.829 | 1.440 | keep | Exp 2：修 `args` `fp64` 并以字面量 `eps` 触发融合 `et_vk.rms_norm.default` |
| `d019be8` | 924.21 | 7/7 | 0.8730 | 1 | 17.836 | 1.166 | keep | Exp 3：`cumsum` 改下三角矩阵乘、5D RoPE `stack` 降 4D、局部 `Conv3d` 折叠 |
| `1ead391` | **1000.00** | **7/7** | **1.0000** | **0** | 17.832 | **0.979** | keep | Exp 4：单帧因果 `Conv3d(T=1)` 整链折叠为 4D，7/7 单分区零回退 |

全部 7 模块数值对齐验证（对比未改写 PyTorch eager）：4 个模块 `MAE = 0.00e+00` 逐比特一致，`moss_rope_time` `1.03e-08`，`moss_te_hybrid` `2.50e-08`，`krea2_vae_block` `1.22e-07`。

## 3. Phase 2 量化、真实宽度缩放与 `.ptn` 实验结果

### 3.1 TorchAO 量化在 ET-VK 的表现（代理模块）

| 目标模块 | 量化方案 | 导出 | `pte_mb` | `mem_plan_mb` | `vk_node_ratio` | `vk_part` | `heavy_fb` | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `moss_dit_block` | `fp32` | ok | 3.272 | 0.072 | 1.0000 | 1 | 0 | 基准 |
| `moss_dit_block` | `int8_wo` | ok | 0.850 | 3.479 | 0.8065 | 1 | 0 | `permute_copy` 落 CPU，arena 涨 48 倍 |
| `moss_dit_block` | `int8_da_int8_w` | fail | — | — | — | — | — | `aten._int_mm` 不在 Core ATen opset |
| `moss_dit_block` | **`int4_wo_g128`** | ok | **0.455** | **0.072** | **1.0000** | **1** | **0** | **7.2x 压缩，融合 `et_vk.linear_q4gsw`** |
| `krea2_dit_block` | `fp32` | ok | 3.907 | 0.076 | 1.0000 | 1 | 0 | 基准 |
| `krea2_dit_block` | `int8_wo` | ok | 1.020 | 4.170 | 0.6190 | 1 | 0 | 同上，arena 暴涨 55 倍 |
| `krea2_dit_block` | **`int4_wo_g128`** | ok | **0.547** | **0.076** | **1.0000** | **1** | **0** | **7.1x 压缩，单分区零回退** |
| `moss_te_hybrid` | `fp32` | ok | 4.155 | 0.062 | 1.0000 | 1 | 0 | 基准 |
| `moss_te_hybrid` | `int8_wo` | ok | 1.083 | 4.344 | 0.3846 | 1 | 0 | 同上，arena 暴涨 70 倍 |
| `moss_te_hybrid` | **`int4_wo_g128`** | ok | **0.578** | **0.062** | **1.0000** | **1** | **0** | **7.2x 压缩，单分区零回退** |

注：`int8_da_int4_g128` 需将参数名由 `granularity=` 改为 `weight_granularity=`，留待下一窗口测试是否激活 `et_vk.linear_dq8ca_q4gsw`。

### 3.2 真实宽度与长序列缩放（含 `.ptd` 外置分片）

| 配置 | 导出 | `pte_mb` | `ptd_mb` | `mem_plan_mb` | `vk_node_ratio` | `heavy_fb` | 耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `MOSSDiTBlock` (`dim=3072, FP16, seq=64`) | ok | 216.04 | — | 0.80 | 1.0000 | 0 | 21.03 s |
| `MOSSDiTBlock` (`dim=3072, FP16, seq=512`) | ok | 216.04 | — | 6.16 | 1.0000 | 0 | 21.43 s |
| `MOSSDiTBlock` (`dim=3072, FP16, seq=1024`) | ok | 216.04 | — | 12.29 | 1.0000 | 0 | 24.46 s |
| **`MOSSDiTBlock` (`dim=3072, int4_wo_g128, .ptd 64M`)** | **ok** | **0.02** | **57.39** | **1.60** | **1.0000** | **0** | **21.58 s** |
| **`Krea2DiTBlock` (`dim=6144, kvheads=12, int4_wo_g128`)** | **ok** | **296.63** | — | **3.20** | **1.0000** | **0** | **69.47 s** |

关键容量推算：
- **MOSS-Image 42 层 DiT**：`int4_wo_g128` 约 **2.41 GB**（`57.39 MB x 42`），比 FP16（9.07 GB）小 3.8 倍，甚至低于 `main` 当前的 Q4_K GGUF（3.10 GB），且支持 `.ptd` 外置权重分片（注意：`external_constants_max_data_bytes` 必须 >= 最大单个打包权重张量，实测 16 MB 会报 `buffer 10 has 25165824 bytes`，设 64 MB 后通过）。
- **Krea 2 28 层 DiT**：`int4_wo_g128` 约 **8.31 GB**（`296.63 MB x 28`），对比 BF16（约 33 GB）大幅压缩，但对 8~12 GB 手机仍需层流式或分片加载。

### 3.3 ExecuTorch Native (`.ptn`) 首测

- **4/7 通过**：`moss_dit_block`（3.293 MB）、`moss_vae_block`（0.801 MB）、`krea2_text_fusion`（1.813 MB）、`krea2_vae_block`（1.911 MB）。
- **3/7 失败**（`moss_rope_time`、`moss_te_hybrid`、`krea2_dit_block`）：全部报同一错误 `RuntimeError: 0 in strides is not supported for ExecuTorch.`（源于广播/expand 产生的 stride=0 视图），后续加 `.contiguous()` 改写即可复测。

## 4. 探针 APK v0.2（双真机待测）

- 产物：`artifacts/et-vk-probe.apk`（`43491269` bytes / 43.5 MB，不进版本库）
- 版本：`com.at2i.etprobe` `0.2.0`（versionCode 2），免 root、无网络权限、无后台服务，与正式版 `com.at2i.node` 隔离。
- 校验：`apksigner verify` 通过（v3 签名；v2 已启用请求但被 v3 替代），`zipalign -c -P 16 4` 通过（16 KB 页对齐，适配 Android 15/16）。
- 内置 **9 个 100% Vulkan 测试用例**：7 个 FP32 子图 + **`moss_dit_block_q4g128`** + **`krea2_dit_block_q4g128`**，运行后输出带 `ctx: "app"`、`soc_model`、`load_ms`、`first_ms`、`warm_avg_ms`、`mae`、`vm_hwm_kb` 与 ExecuTorch 日志的 JSON。

## 5. Phase 3 补充实测（W4A8 动态量化 / `seq=4096` / `.ptn` stride=0 根因）

### 5.1 `Int8DynamicActivationIntxWeightConfig`（W4A8，`weight_granularity=PerGroup(128)`）

| 模块 | `pte_mb` | 对比 `int4_wo_g128` | `mem_plan_mb` | `vk_node_ratio` | `vk_part` | `heavy_fb` |
| --- | --- | --- | --- | --- | --- | --- |
| `moss_dit_block` | 0.484 | +6.4% | 0.072 | 1.0000 | 1 | 0 |
| `krea2_dit_block` | 0.583 | +6.6% | 0.076 | 1.0000 | 1 | 0 |
| `moss_te_hybrid` | 0.614 | +6.2% | 0.062 | 1.0000 | 1 | 0 |

### 5.2 `MOSSDiTBlock`（`dim=3072`, FP16）全分辨率缩放曲线

| 序列长度 `seq` | 对应分辨率 | `pte_mb` | `mem_plan_mb` | `vk_node_ratio` | `heavy_fb` |
| --- | --- | --- | --- | --- | --- |
| 64 | 冒烟 | 216.04 | 0.80 | 1.0000 | 0 |
| 512 | 中档 | 216.04 | 6.16 | 1.0000 | 0 |
| 1024 | 512^2 级 | 216.04 | 12.29 | 1.0000 | 0 |
| **4096** | **1024^2** | **216.04** | **49.04** | **1.0000** | **0** |

### 5.3 `.ptn` `0 in strides` 根因

- `moss_rope_time`：`torch.meshgrid` 产出 `stride=[1, 0]` 与 `[0, 1]`。
- `moss_te_hybrid` / `krea2_dit_block`：导出的 ATen 图中无 0 stride 节点，错误发生在 `to_native` 内部 lowering 阶段（`repeat_interleave` / `expand` 广播视图）。

### 5.4 探针 APK 发布通道

- 直接通过插件代理上传 `uploads.github.com` 返回 `HTTP 401: Bad credentials`（`api.github.com` 正常），已添加 `.github/workflows/et-vk-probe.yml`（`workflow_dispatch`，利用 Actions 内置 `GITHUB_TOKEN` 复现构建并发布 prerelease；注意 GitHub Actions 要求 workflow 文件存在于默认分支 `main` 才能手动触发，或在合并该 workflow 后运行）。
- 本机已构建好的 APK SHA-256：`45c881a81a00be90e3a194c5098d668ec149f4bba770e338b8fc4261230836d6`。

## 6. 下一窗口待推进

1. 在 `experiment.py` 消除 `torch.meshgrid` 的 0-stride（改写为显式 `contiguous`）并继续定位 `to_native` 内部 lowering 对 `repeat_interleave` / `expand` 的处理；把 `cumsum` 升级为 `chunk=64` 的 `O(S)` 实现。
2. 将 `int8_da_int4_g128`（W4A8）用例加入探针 APK v0.3，对比 `q4gsw` vs `dq8ca_q4gsw` 在真实 **天玑 9400+（Immortalis-G925）** 与 **骁龙 8+ Gen 1（Adreno 730）** 上的速度与 MAE。
3. 核验真实宽度 `MOSSDiTBlock` W4A8 + `.ptd` 外置分片及 `Krea2DiTBlock` W4A8 + `.ptd` 外置分片体积。

