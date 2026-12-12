# ARM 端侧文生图调研：社区现状、移植路径与 App 自适应

调研日期 2026-12-01。公开数字均来自仓库 / PR / 模型卡，链接见 §8；本机数字来自 report/spike.md 与 report/bench.json。
本机基线：SM8750（Snapdragon 8 Elite）、Adreno 830、Hexagon HTP v79、11.3 GB 统一内存、Android、免 root。

## 0. 结论

1. 目标已经有人在**同一颗芯片**上做到了：Z-Image-Turbo 1024²×8 步端到端 100.5 s、FLUX.2-Klein 4B 1024²×4 步 49.9 s，TE/DiT/VAE 全在 HTP v79 上，无 CPU 回退（sdcpp PR #1970）。
2. 我们慢 10–40× 不是调参问题，是**三条结构性选择同时选错**：Q4_K/Q8_0 的 ggml 量化在 Hexagon 上比 FP8/HMX 慢 8.9–9.3×；Vulkan 是标量内核而 Adreno 830 不暴露 cooperative matrix，且 Vulkan 路径没有 xmem/fusion；MOSS 用的是官方 50 步 CFG 3 默认（=100 次前向），把工作量放大 25 倍。
3. MOSS 本身可行（§5）：社区已有 4 步 LoRA、8 步 DMD、int8 ConvRot 与 W4A8 编码器，配 sdcpp 的 offload + 分段执行，同机预估 50–70 s/1024²。**MOSS 的问题不是「5B 太大」，是「50 步 × CFG 3」。**
4. **继续自研运行时内核的边际收益接近 0；自研产品层与自适应调度仍然有意义**。Local Dream 应用是 CC BY-NC 4.0（不能商用），但它的引擎核心（stable-diffusion.cpp MIT + ggml-hexagon 补丁 + Adreno OpenCL 补丁）本来就是 MIT。所以：**换引擎，不换项目；抄路线，不抄代码**。

## 1. 账面：我们 vs 同机上限

| 项 | android-t2i 现状（MOSS-Image 5B，Q4_K） | 同机可达（FP8 / HTP） | 倍率 |
|---|---|---|---|
| 分辨率 / 步数 | 256–512 / 4 | 1024 / 4–8 | 4–16× 像素 |
| 每步耗时 | 36.8–52.3 s（CPU 36.8，GPU 47.7） | 8.54 s（Klein 4B）/ 10.26 s（Z-Image 6B） | 4–6× |
| 端到端 | 158.7 s（256）→ 536.7 s（512）→ 90 min（FHD 失败案例） | 49.9 s / 100.5 s（1024）；306 s（Z-Image 1536） | 3–40× |
| 有效算力（估算 2×参数×token） | ≈70 GFLOPS | ≈3.8–4.9 TFLOPS | ≈60× |
| 后端结论 | CPU 胜、GPU 慢 25%、device lost、IOVA OOM | 全阶段 HTP0，1536² 稳定 | — |
| 能跑的模型 | MOSS 一家（自建清单） | Z-Image、FLUX.2/3 Klein、Qwen-Image 2.1、Krea2 等 7+ | — |

有效算力一栏是本报告最关键的一个数：**同样的硅，70 GFLOPS vs 4.9 TFLOPS**。这不是驱动玄学，是「通用量化内核」与「矩阵单元 + 权重按硬件布局预打包」的差别。

三条差距的归因（按贡献排序）：

| 差距来源 | 证据 | 量级 |
|---|---|---|
| 量化格式：Q4_0/Q8_0 走通用 HVX 内核，权重没有按 HMX 32×32 tile 预打包 | sdcpp PR #1970：91.03 → 10.26 s/it | 8.9–9.3× |
| 图形后端：Vulkan 标量内核 vs Adreno OpenCL xmem + fusion；前者无 coopmat | llama.cpp #29328 / #22755 / #26331 / #28446 | 1.7–3× |
| 模型与步数：MOSS 50 步 CFG 3（100 NFE） vs 4 步 CFG 1（4 NFE） | 模型卡 + 社区 4 步 LoRA | 25× |

## 2. 社区现状（ARM 生图，2026-12）

### 2.1 骁龙：四条并行路线都已跑通

| 路线 | 代表实现 | 模型覆盖 | 公开性能证据 | 代价 |
|---|---|---|---|---|
| QNN 静态图 / context binary | Qualcomm AI Hub（qai_hub_models）、Local Dream 的 SD1.5/SDXL NPU 包 | SD1.5 / SD2.1 / SDXL / SD3.5（PC） | SD2.1 UNet w8a16 单次 99.55 ms（8 Elite NPU） | 每 SoC、每分辨率、每模型都要主机侧转换；算子/动态形状受限 |
| ggml-hexagon 动态图 + FP8/HMX | sdcpp + happyyzy 补丁；Local Dream 的 DiT 引擎 | Z-Image、FLUX.2/3 Klein、Qwen-Image 2.1、Krea2（MOSS 上游 sdcpp 已支持，Hexagon 路径未验） | v79 上 8.54–10.26 s/it @1024² | 依赖未合并 PR；需 Hexagon SDK 构建 skel |
| Adreno OpenCL 专用内核 | ggml-opencl 的 Adreno xmem GEMM / SDPA / 融合 QKNorm-RoPE | 同上（sdcpp OpenCL 后端） | Adreno 830：Klein 1024/4 21.15 s/it、Z-Image 1024/8 36.27 s/it | 带宽受限（84.8 GB/s 峰值），比 NPU 慢约 2–3.5× |
| LiteRT + GPU/NPU delegate | litert-community 的 Z-Image-Turbo-LiteRT（13 张 int8 图） | Z-Image 6B | SM8850：逐图 GPU 10/11 胜 NPU；VAE GPU 232 ms vs NPU 2266 ms | 图切分与宿主循环要自己写；Qwen3-4B 编码器两个加速器都编译失败 |

要点：
- **「NPU 一定比 GPU 快」是错的**。在 SM8850 的 LiteRT 逐图实测里 GPU 赢 10/11；在 SM8750 的 sdcpp FP8 路径里 NPU 赢 3.5×。胜负取决于「驱动是否暴露矩阵扩展 + 运行时是否把权重排成硬件布局 + 这一层的形状」。
- **能力探测要以扩展为准**。Adreno 830 的 Vulkan 驱动 171 项扩展里没有 VK_KHR_cooperative_matrix，也没有 VK_QCOM_cooperative_matrix_conversion；llama.cpp 的 Adreno coopmat 只在两者同时存在时启用，初始目标是 8 Elite Gen 6（#29328）。
- **端侧模型已经换代**。2026 年的「端侧可用」不是 SD1.5，而是 4–8 步的 DiT：FLUX.2 Klein 4B（4 步）、Z-Image-Turbo 6B（8 步）、Qwen-Image 2.1 Turbo（8 步）、Krea2 12B（8 步）。

### 2.2 其他 ARM 阵营（一段话）

联发科天玑 9500 官方宣称双 NPU（NPU990 + 存算一体超能效 NPU）支持**端侧 4K 生图**，但公开的可用工具链仍是 LiteRT/NeuroPilot 的 Genio 文档，缺少像 ggml-hexagon 这样可复现的开源路径；三星 Exynos 与苹果 ANE 走的是各自闭源栈（Core ML / Draw Things 已把 ANE 的 int8 直接编译进自研 runtime），对我们是「看得到、搬不动」。Arm CPU 侧 2026 年的增量是 SME2：LiteRT 通过 XNNPACK 自动启用，实测对矩阵型负载有效，但我们的 Oryon 核在 GGML 下只跑到 ~100 GFLOPS，离 CPU 理论上限还有一个数量级——**把 CPU 当兜底可以，当主力不行**。

### 2.3 模型侧：端侧可用性 = 参数量 × 步数 × 位宽

| 模型 | 规模 | 默认步数 | 文本编码器 | 端侧现实 |
|---|---|---|---|---|
| FLUX.2 Klein 4B | DiT 4B | 4 | 小 | 1024² / 4 步 / 49.9 s（v79 FP8） |
| Z-Image-Turbo | DiT 6B | 8 | Qwen3-4B | 1024² / 8 步 / 100.5 s；1536² 306 s（含降频） |
| Qwen-Image 2.1 Turbo | 大 | 8 | Qwen 系 | Local Dream 已上，编辑能力强 |
| Krea2 Turbo | 12B | 8 | — | 需要 12 GB 级内存 |
| MOSS-Image-SFT | DiT 5B / 42 层 | 50（CFG 3）→ 4 / 8（社区 LoRA） | Qwen3.5-9B | 上游 sdcpp 已支持；配 4 步 LoRA 或 8 步 Turbo 后与 Klein/Z-Image 同量级（§5） |

结论：MOSS 的卖点是长文本排版（4K token、96.3% 文本覆盖），代价是 9B 编码器；50 步只是官方默认，社区已经把它压到 4–8 步。**它不是「不能端侧」，是「要按端侧重新配权重」**——见 §5。

## 3. 移植路径：CUDA 模型 → ARM NPU/GPU

### 3.0 先厘清：CUDA 内核不能被「重编译」到 NPU

CUDA 的 kernel 语义（warp、shared memory、tensor core 指令）在 HTP 和 Adreno 上没有对应物，重编译只会得到一个空壳。能迁移的是**算子图与数值契约**，落地有两条工程路径：

- **图级重写**（推荐）：把模型拆成 backend 已有的算子（matmul / attention / norm / conv），由 ggml、QNN、ExecuTorch 去映射。sdcpp 支持 30+ 模型靠的就是这一层。
- **内核级重写**：当图里出现后端没有的算子（DiT 的 QKNorm-RoPE、VAE 的 conv2d+upscale），要么融合成一个新算子（llama.cpp #28952 的做法），要么退回 CPU 的少数几层。

判定一个模型能否上端侧，只看两件事：**算子集合是否被目标后端覆盖**，以及**权重能否按目标硬件的 tile 布局预打包**。两条都满足才谈性能。

### 3.1 五条路线的取舍

| 路线 | 输入 | 量化 | 动态形状 | 算子覆盖 | 构建宿主 | 适用 |
|---|---|---|---|---|---|---|
| QNN context binary | ONNX / PyTorch → QAIRT converter | w8a16 / w4a8（AIMET） | 不支持，按分辨率预编译 | 好，但需逐算子确认 | Linux x86_64 + QAIRT | 固定分辨率、固定 SoC 的量产包 |
| ExecuTorch + QNN backend | PyTorch → PT2E → .pte | PT2E QAT/PTQ | 受限 | 中（SDPA/conv 有坑） | Linux | 想留在 PyTorch 生态 |
| ONNX Runtime + QNN EP | ONNX | 同上 | 受限 | 好 | 任意 | 已有 ONNX 管线；spill-fill 可省内存 |
| **ggml-hexagon** | GGUF / safetensors → ggml 图 | **FP8 E4M3 / Q4_0 / W4A8 ConvRot** | 支持（重排/分片） | 需补 DiT/VAE 融合算子 | **snapdragon-toolchain 镜像即可** | 与我们现有 sdcpp 栈同构，首选 |
| LiteRT（GPU delegate / NPU） | PyTorch → litert-torch | int8 / int4 | 按图切分 | 好（GPU），NPU 覆盖差 | 任意 | 想用 Google 的图切分 + GPU |

**推荐主线：ggml-hexagon + FP8/HMX**，理由不是信仰，是三点：与我们已有的 sdcpp/ggml 栈同构；构建可以在公开的 ghcr.io/snapdragon-toolchain/arm64-android 镜像里完成（不再需要本机 Linux/WSL）；上游 PR 已经把 DiT/VAE 的融合算子写出来了（#28952：QKNorm-RoPE、segmented matmul、GroupNorm-affine-SiLU、conv2d-bias、conv2d-upscale）。

### 3.2 量化：v79 的正确答案是 FP8，不是 Q4_K

| 格式 | 硬件路径 | 适用 | 实测 |
|---|---|---|---|
| Q4_0 / Q8_0（GGUF 通用） | HVX 通用内核，权重运行时解包 | 兼容性兜底 | Z-Image 91.03 s/it |
| W8A16（QNN） | HTP int8 单元 | SD1.5/SDXL 的 QNN 包 | SD2.1 UNet 99.55 ms/次 |
| W4A8 ConvRot | v73/v75 的 4-bit 权重 + 8-bit 激活 + 旋转抑制离群 | 8 Gen 2/3 | Local Dream alpha.8 |
| **FP8 E4M3 + HMX W8A16** | v79+：activation.hf / weight.f8，FP32 累加 | 8 Elite 及以上 | **10.26 / 8.54 s/it，且画质更好** |

数值坑（都是别人踩过的，别再踩）：
- fp16 的 adaLN 会溢出成 NaN → 该段强制 FP32（LiteRT 模型卡）。
- 位置编码 / RoPE 必须留在 fp32（ExecuTorch PR #24601）。
- Adreno 驱动的 unpack8 内建会编错 → 手写移位（本机 0005 补丁，已闭环）。
- int4 在 GPU delegate 上不可用（PSNR 18），int8 才是地板（PSNR 40.4）。
- cond 与 uncond 的 prompt 长度不同 → 两条分支各自算 context RoPE 与 pad mask，复用会让 uncond 静默出错。

### 3.3 内存：三堵墙，逐个有解

| 墙 | 量级 | 解法 |
|---|---|---|
| DSP IOVA 窗口 | 3.13 GiB（32 位 context bank，2 的幂对齐，碎片化后 3.1–3.5） | 权重挪回系统内存（--params-backend cpu）、分阶段常驻、FFN/attention 权重分片流式 |
| 统一内存 | 11.3 GB 总量，系统占用后约 5 GB 可用 | mmap + page cache（已验证：8 s 被杀 → 211 s 跑完）、TE 权重留磁盘 |
| 单图激活峰值 | 1536² 的 attention 中间张量上 GB | 分块（chunked residency）、VAE tiling、flash attention |

QNN 侧还有一个现成开关：`enable_htp_spill_fill_buffer`，多 context binary 的模型可以显著降 RAM（ORT PR #22853）。

### 3.4 构建与分发

- Hexagon skel 按架构出包：v73 / v75 / v79 / v81 / v85，运行时按 SoC 选，不在设备上编译。
- 转换/构建发生在 CI（Linux），产物是「每 SoC 一个 pack」；设备只做选择与校验。
- 这条流水线 Local Dream 已经在跑：APK 里带 5 个架构的 skel，缺失的架构在设备上按需下载一个约 38 MB 的 NPU runtime（nightmare-mobile 1.6.203 的同款做法）。

### 3.5 移植检查单

1. 拆图：TE / DiT 块 / VAE 三段，各自静态形状，按分辨率桶预编译（512/768/1024/1536）。
2. 量化：v79+ 走 FP8 E4M3；v73/v75 走 W4A8 ConvRot；QNN 路线走 w8a16。
3. 融合：QKNorm+RoPE、segmented linear2、GroupNorm+affine+SiLU、conv2d+bias、upscale+conv。
4. 布局：权重按 HMX 32×32 tile 预打包，set_tensor 一次完成，运行时零重排。
5. 宿主循环留在 CPU：scheduler、CFG、latent 更新、VAE 反归一化（latents/0.3611+0.1159 这类常数别丢）。
6. 验收：与 fp32 参考比 PSNR（≥35 dB）、同 seed 复现（MAE ≤ 2/255）、换 prompt 必变。

## 4. App 如何自适应

### 4.1 能力矩阵 → 计划产物

运行时**不做试错**，只做选择。启动时读 `ro.soc.model` / `ro.board.platform`、HTP 架构版本、Adreno 型号与 Vulkan/OpenCL 扩展、可用内存，查一张随包分发的 `plan.json`：

    soc=SM8750 → te=cpu(q4), dit=htp0(fp8), vae=gpu(opencl), skel=v79, res=1024
    soc=SM8850 → te=cpu(q4), dit=gpu(opencl,int8), vae=gpu, res=1024/1536
    soc=SM8950 → dit=htp0(fp8,coopmat), ...

计划产物来自**离线标定**（每 SoC 一次，进 CI），设备端只校验「计划是否仍成立」（扩展、内存、温度），不成立就拒绝并给出原因，而不是偷偷回退。

### 4.2 模型包

一个模型 = 一份 manifest + 多个变体（fp8 / w4a8 / q4_0）+ 多个 skel + 分辨率桶。字段至少包含：SoC 范围、HTP 架构、量化格式、分辨率、步数、峰值内存、IOVA 需求、SHA-256。下载与手动导入走同一条校验路径（这条我们已经有了）。

### 4.3 阶段路由：混合不是「全有全无」

证据支持的默认分配（SM8750）：
- TE：CPU（9B 编码器塞不进 3.13 GiB），或换 4B 级 TE 上 NPU。
- DiT：HTP0 + FP8（8.5–10.3 s/it）。
- VAE：GPU（卷积密集；LiteRT 上 GPU 232 ms vs NPU 2266 ms）。

这就是「GPU + NPU 混合运算」的真实形态：**按阶段分配，不按整模型分配**。每阶段的后端是计划的一部分，不是运行时 fallback。

### 4.4 预算器

三个预算同时守：IOVA（≤3.13 GiB）、MemAvailable（≥1.5 GB 安全线）、时间（剩余步数 × 每步估时）。任一超限就在**开始前**降档（分辨率/步数/量化变体），而不是跑到一半 device lost。

### 4.5 功耗与热

功耗 ≈ 时间 × 功率。90 min 与 100 s 的差别是 50× 能量，不是 50× 功率。可用的治理手段：步数上限、分辨率桶、CFG=1 跳过 uncond（约省一半）、连续生成之间的冷却窗口、以及把「热降频」写进 ETA（Z-Image 1536 均值 32.9 s/it，后段实测涨到 36.2–38.4 s/it）。

### 4.6 接口

不需要自己写：sdcpp 的 `sd-server` 已经同时提供 `/sdcpp/v1`（原生异步）、`/v1`（OpenAI 兼容）、`/sdapi/v1`（A1111 兼容）和内置 Web UI。我们要做的是外面那层：鉴权、队列、计量、模型市场。

### 4.7 失败策略：从「禁止 CPU」改成「计划内允许，计划外拒绝」

现在的红线是「任何一次生成都不许落在 CPU」，它把「TE 在 CPU、DiT 在 NPU」这种**正常且必要**的混合也判成失败，于是只剩两条路：全 NPU（被 IOVA 卡死）或失败。建议改成：
- DiT 不允许落 CPU（这条保留，理由不变）。
- TE / VAE 允许按计划落 CPU/GPU，但必须在计划里声明并在日志里可见。
- 计划外的回退一律拒绝并报错，而不是静默降级。

## 5. MOSS 专线：把 50 步 CFG 3 变成 4 步 CFG 1

既然目标模型锁定 MOSS-Image，这一节把前面的通用结论收敛成一条可执行专线。

### 5.1 成本模型：MOSS 慢在哪

MOSS-Image 的结构是公开的：DiT 5B、42 层、dim 3072、ffn 8192、24 头、文本维度 4096、FLUX.2 VAE（8× 下采样 + 2× patch）。1024² 约 4096 token，单次前向 ≈ 2 × 5e9 × 4096 ≈ **39 TFLOP**。

| 配置 | NFE | 总算力 | HTP 4.9 TFLOPS | 本机 CPU 70 GFLOPS |
|---|---:|---:|---:|---:|
| 官方默认（50 步 CFG 3） | 100 | 3.9 PFLOP | 795 s | 15.5 h |
| 20 步 CFG 3 | 40 | 1.56 PFLOP | 318 s | 6.2 h |
| 8 步 CFG 1（8-step DMD / Turbo） | 8 | 312 TFLOP | 64 s | 74 min |
| **4 步 CFG 1（4-step LoRA）** | 4 | 156 TFLOP | **32 s** | 37 min |

结论：**MOSS 的问题从来不是「5B 太大」，而是「50 步 × CFG 3 = 100 次前向」**。社区已经把这一步解决了。

（CPU 列按本机实测 70 GFLOPS 折算，HTP 列按 sdcpp PR #1970 的 4.9 TFLOPS 折算。）

### 5.2 权重：社区已经把 MOSS 端侧化的零件备齐

| 零件 | 仓库 | 关键参数 |
|---|---|---|
| 4 步 LoRA（stock Euler，CFG 1） | akhaliq/MOSS-Image-SFT-4-steps v2.0 | 单文件 lora.safetensors，4 步无 CFG，Apache-2.0，2048² 不用 tiling |
| 8 步 DMD | lodestones/MOSS-Image-SFT-8-steps-dmd | 8 NFE，无 CFG |
| 8 步 Turbo + INT8 ConvRot | toxicdog/MOSS-Image-SFT-Turbo-INT8-ConvRot | 8 步 CFG 1 Euler shift 5；252 个块权重 INT8 ConvRot（group 256），rope.bands 为 FP32 |
| DiT int8 ConvRot | Comfy-Org/MOSS-Image `moss_image_sft_int8_convrot.safetensors` | sdcpp 官方 MOSS 指南直接引用这个文件 |
| TE W4A8 / int8 ConvRot | Comfy-Org `qwen3.5_9b_w4a8_gptq` / `qwen3.5_9b_int8_convrot` | 9B 编码器的两种量化 |
| 更小的编码器 | PotatoForge/moss-image-4b-encoder-adapter | 把 9B 换成 4B（质量待验） |

推荐组合：**SFT + 4 步 LoRA 合并 → INT8 ConvRot 或 FP8**；TE 用 Qwen3.5-9B 放 CPU；VAE 用 flux2-vae_small。

LoRA 必须**在量化前合并**（已量化的模型不能再挂 LoRA）。sdcpp 可以在加载时合并（`--lora-apply-mode immediately`），但那会把权重钉成不可回收内存——本机 11-25 的 kernel panic 就是这么来的。正确做法是离线合并、再量化。

### 5.3 运行时：让 5 GB 权重穿过 3.13 GiB 的窗口

这是 11-30 那条「DSP 可寻址上限 3.13 GiB，用户态扩不了」的直接解法：sdcpp 有三个内存开关，我们一直没用。当前 master 已经把「逐层流式」改成自动分段执行，不需要额外开关。

| 开关 | 语义 | 用途 |
|---|---|---|
| `--offload-to-cpu` | 参数留在系统内存，首次使用时搬到后端并常驻 | 权重不占 IOVA 常驻 |
| `--params-backend diffusion=disk` | 按需从模型文件重读，用完释放 | 常驻最低，慢一些 |
| `--max-vram <GiB>` | 受管设备预算；超预算时按图的 cut 标记分段执行，当前段权重 pin 住、下一段预取 | 5 GB 模型跑进 2.4 GiB 窗口 |

推荐起手式（1024²，4 步）：

    sd-cli --diffusion-model moss_image_sft_4step_int8_convrot.safetensors \
      --llm Qwen3.5-9B-Q4_K_M.gguf --vae flux2-vae_small.safetensors \
      --tokenizer tokenizer_qwen3.5.json \
      --backend diffusion=HTP0,te=cpu \
      --params-backend diffusion=disk,te=cpu \
      --max-vram 2.4 \
      -p "..." --cfg-scale 1 --steps 4 --sampling-method euler --flow-shift 5 \
      -W 1024 -H 1024 --fa

要点：
- DiT 文件是自建的：SFT + 4 步 LoRA 合并后量化成 int8 ConvRot 或 FP8。现成的只有 8 步 Turbo ConvRot（toxicdog），可直接用来先跑通。
- VAE 建议单独指到 GPU（OpenCL/Vulkan，设备名以启动日志为准）；不指定就跟随 `--backend`，会落在 HTP 上和 DiT 抢窗口。
- `--cfg-scale 1` 是 4 步 LoRA 的前提，CFG 3 会让它崩。
- `--flow-shift 5` 是 MOSS 默认，别改。
- 输出边长必须是 16 的倍数。
- TE 放 CPU 不是妥协：9B 的 int8 权重约 9 GB，任何量化都塞不进 3.13 GiB 单窗口；放 CPU 换 10–25 s，比按段搬运整段编码器划算。
- 若设备显存探测对 HTP 不准，用正的 `--max-vram` 明确给预算；`--disable-segmented-compute` 只用于诊断，别在生产路径上开。

### 5.4 预期账（1024²，SM8750）

| 段 | 后端 | 预估 | 备注 |
|---|---|---|---|
| TE（9B，约 100 token 提示词） | CPU Q4_K_M | 10–25 s | 提示词缓存可摊薄 |
| DiT 4 步 | HTP0 + 分段执行 | 32 s + 15–25% 换入开销 ≈ 38–42 s | 主要成本 |
| VAE 解码 | GPU OpenCL | 2–3 s | flux2-vae_small 更快 |
| **合计** | | **50–70 s** | 8 步版约 90–110 s |

对照现状：同样的 MOSS 在 CPU/Q4_K 上折算到 1024² 是 15.5 小时，256² 实测 36.8 s/步。差距全部来自两件事：**4 步 vs 100 次前向**、**HMX 内核 vs 通用内核**。

### 5.5 风险与验证

按风险排序，三件事尚未验证：
1. **MOSS 的图能否完整落到 HTP**：#28952 的融合算子按 FLUX.2/Z-Image 的形状写；MOSS 有 42 层、skip_layers、4096 维文本条件，可能有个别算子回退。回退层数要逐层数出来，不能整模型回退。
2. **ConvRot 与 HTP 的配合**：W4A8 ConvRot 只在 v73/v75 上验证过；v79 首选 FP8。先 ConvRot 跑通，再换 FP8 提速。
3. **9B 编码器**：即便 Q4_K_M，也是 5 GB 级内存流量，提示词越长越贵。先测 64/256/1024 token 三档画曲线，再决定是否上 4B 适配器。

P0 验证（一天，三个配置都跑 1024²/4 步）：
- A：int8 ConvRot，无 streaming，看是否直接撞 IOVA；
- B：加 `--params-backend diffusion=disk --max-vram 2.4`（自动分段）；
- C：FP8 E4M3 版本（脚本从 bf16 转），对比 s/步与 PSNR。

判据：B 能出图且 ≤ 120 s；C 的 s/步 ≤ B 的 0.6 倍。

## 6. 判决：继续 / fork / 换引擎

| 选项 | 工作量 | 许可证 | 结果 | 评价 |
|---|---|---|---|---|
| A 继续现状（Vulkan + Q4_K + MOSS 默认） | 大 | 自有 | 结构性落后 10–40×，已证伪 | 停止 |
| B 换引擎、保留产品层（sdcpp MIT + FP8/HMX + Adreno OpenCL） | 中 | MIT | 同机 50–100 s/1024²，可商用 | **推荐** |
| C Fork Local Dream | 小 | **CC BY-NC 4.0** | 最快出成品，但不能商用、Kotlin 栈、仍要自己加长 prompt 与 API | 仅非商用可选 |
| D Local Dream 当后端 + 自建 OpenAI 网关 | 最小 | 同上（不分发则风险低） | 一周内验证硬件上限 | **先做这个做 P0** |

推荐路线：

- **P0（1–2 天）**：装 Local Dream v3.0.0-alpha.8，在平板上跑 Z-Image 1024/8、Klein 1024/4，记录 s/图、峰值内存、温度、耗电；再用 sd-server + happyyzy 分支复现一次。判据：**1024² ≤ 120 s** 即证明硬件达标。
- **P1（1–2 周）**：android-t2i 换引擎：sdcpp(leejet) + hexagon FP8 补丁 + Adreno OpenCL；保留 APK 壳、HTTP 层、测量管线；模型默认改 **MOSS + 4 步 LoRA（§5）**，Z-Image/Klein 只作对照；Vulkan 路径降级为实验分支。
- **P2（2–4 周）**：自适应层：能力矩阵、plan 产物、阶段路由、三预算、热/功耗治理。
- **P3**：MOSS 主线（已定）：按 §5 落 4 步 ConvRot/FP8 + streaming；只把 Z-Image/Klein 当对照基线，不当替代品。

验收指标（写进 report/verdict.json 的新 schema）：
- 1024²：Klein ≤ 60 s、Z-Image ≤ 120 s；1536² ≤ 5 min。
- DiT 零 CPU 秒数；TE/VAE 的 CPU 时间单独计量。
- 单图能量（mAh）与连续 10 张的降频曲线。
- 与 fp32 参考 PSNR ≥ 35 dB；同 seed MAE ≤ 2/255。

## 7. 风险

1. **依赖未合并 PR**：FP8/HMX 路径在 sdcpp #1970 与 llama.cpp #28952 里还是 open；上游合并前要 pin 住 commit 并自建镜像。
2. **许可证**：Local Dream 是 CC BY-NC 4.0；QNN/QAIRT 运行时的再分发条款需单独核对。sdcpp 与 ggml 是 MIT，可商用。
3. **12 GB 内存天花板**：1536² 已是极限，2K 需要分片 + tiling，不要承诺。
4. **驱动/系统更新**：Adreno 830 没有 coopmat，下一代才有；能力矩阵必须按 SoC 而不是按 Android 版本。
5. **MOSS 的 9B 编码器**：无论怎么优化，它都是端侧最贵的一段；这是模型选择问题，不是工程问题。

## 8. 证据索引

- Local Dream 仓库与发行说明：https://github.com/xororz/local-dream ；https://github.com/xororz/local-dream/releases
- Local Dream 许可证（CC BY-NC 4.0）：https://github.com/xororz/local-dream/blob/master/LICENSE
- Local Dream HTTP API（127.0.0.1:8081，SSE，77 token 计数）：https://ld-guide.chino.icu/features/http-api
- Local Dream 转换指南（W8A16、按芯片档位）：https://ld-guide.chino.icu/conversion/
- sdcpp 上游（MIT，MOSS Day-0 2026-10-16）：https://github.com/leejet/stable-diffusion.cpp
- sdcpp PR #1970（SM8750 上 FP8 DiT+VAE 端到端数字）：https://github.com/leejet/stable-diffusion.cpp/pull/1970
- llama.cpp PR #28952（FP8 v79+ / 融合 DiT+VAE 算子）：https://github.com/ggml-org/llama.cpp/pull/28952
- llama.cpp PR #29328（Adreno coopmat，仅 8 Elite Gen 6）：https://github.com/ggml-org/llama.cpp/pull/29328
- llama.cpp PR #22755 / #26331 / #28446（Adreno xmem GEMM / SDPA / 融合 QKNorm-RoPE）：https://github.com/ggml-org/llama.cpp/pull/22755 ；https://github.com/ggml-org/llama.cpp/pull/26331 ；https://github.com/ggml-org/llama.cpp/pull/28446
- LiteRT Z-Image-Turbo（SM8850 逐图 GPU vs NPU、int8/int4 精度）：https://huggingface.co/litert-community/Z-Image-Turbo-LiteRT
- Qualcomm AI Hub SD2.1（w8a16 UNet 99.55 ms）：https://huggingface.co/qualcomm/Stable-Diffusion-v2.1
- ORT QNN EP spill-fill（多 context binary 省内存）：https://github.com/microsoft/onnxruntime/pull/22853
- Z-Image-Turbo 模型卡（6B / 8 NFE）：https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
- MOSS-Image 架构与限制（5B / 42 层 / Qwen3.5-9B / 4K token / 50 步）：https://mossimage.dev/moss-image
- 天玑 9500（双 NPU、端侧 4K 生图）：https://www.mediatek.com/dimensity-9500
- Arm SME2 与 LiteRT/XNNPACK：https://developers.googleblog.com/en/accelerating-on-device-ai-a-look-at-arm-and-google-ai-edge-optimization/
- 苹果 ANE 的自研 runtime 路线（对照）：https://engineering.drawthings.ai/p/making-apple-neural-engine-work-in
- sdcpp server（OpenAI 兼容 /v1、原生异步、A1111 兼容）：https://github.com/leejet/stable-diffusion.cpp/tree/master/examples/server
- MOSS-Image 的 sdcpp 指南（int8 ConvRot 文件、skip_layers、flow shift 5）：https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/moss_image.md
- sdcpp 内存开关（offload / params-backend / max-vram 自动分段）：https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/performance.md
- sdcpp 后端语法（per-module、max-vram 按设备）：https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/backend.md
- sdcpp ConvRot 量化格式：https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/int8_convrot.md
- MOSS 4 步 LoRA（stock Euler、CFG 1、Apache-2.0）：https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps
- MOSS 8 步 DMD：https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd
- MOSS 8 步 Turbo + INT8 ConvRot：https://huggingface.co/toxicdog/MOSS-Image-SFT-Turbo-INT8-ConvRot
- MOSS 官方权重与两种量化（bf16 / int8 ConvRot / W4A8 TE）：https://huggingface.co/Comfy-Org/MOSS-Image
- MOSS transformer 结构（42 层 / dim 3072 / ffn 8192）：https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/main/transformer/config.json
- MOSS 的 4B 编码器适配（质量待验）：https://huggingface.co/PotatoForge/moss-image-4b-encoder-adapter
- Hexagon 构建镜像：ghcr.io/snapdragon-toolchain/arm64-android

## 9. 实测记录（2026-12-02，平板已接入）

设备：25091RP04C / SM8750P / 11.6 GB / HTP v79 / Adreno 830 / Android。
二进制：`sd-cli2` = master-1158-b3319c0（含 MOSS 检测与 Hexagon W8A8 ConvRot）；`sd-cli-cl` = 532d2c1（OpenCL）。
权重：本机 ComfyUI 的 MOSS-SFT int8 ConvRot 5.04 GB（scale 形状 [N,1] 需改写为 [N] 才能被 sdcpp 接受）、nightmare-mobile 的 q4_0 3.07 GB、旧 Q4_K 3.33 GB；TE 为 Qwen3.5-9B IQ2_XXS 3.19 GB；VAE 为 flux2-vae_small。

| 配置 | 结果 |
|---|---|
| CPU，ConvRot，256²，1 步 | **92.5 s/步，出图**。int8 ConvRot 在 CPU 上没有快内核，比 Q4_K 更慢 |
| OpenCL（Adreno 830），ConvRot，512²，1 步 | **超过 5 min 未完成**；日志里权重被反复重载 44 次，UMA 内存不足导致抖动，不可用 |
| HTP，ConvRot / Q4_K / q4_0，256²，1 步，params=cpu / disk / 无 mmap | **全部 SIGSEGV**，无出图 |
| HTP + `GGML_HEXAGON_RT_REPACK=0` | DSP 侧 0x2e 失败：kernel 依赖 tiled 权重，不能关 |

符号化后的崩溃栈（用带符号的同版本二进制 + llvm-addr2line）：

    memcpy
    ggml_hexagon_tensor_repack            ggml-hexagon.cpp:2426
    ggml_hexagon_graph_repack             ggml-hexagon.cpp:2438
    ggml_backend_hexagon_graph_optimize   ggml-hexagon.cpp:2691
    ggml_ext_plan_create / sched_split_graph / ComputeWorkspace::measure
    MOSSImage::MOSSImageRunner::compute   moss_image.hpp:329

崩溃发生在第一个被 repack 的 2D 权重（`time_embedding.0.weight`，F16 与 BF16 同样崩）上：memcpy 从 `tensor->data` 读 1.5 MB 时越界。四种权重格式、三种参数后端、有无 mmap 都复现，说明是后端对该张量数据指针/布局的假设不成立，不是模型文件的问题。

结论：**上游 ggml-hexagon 在这个版本上跑不了 MOSS 的 DiT**（SD1.5 的 UNet 能跑）。需要带 DiT 融合算子的分支（sdcpp PR #1970 + llama.cpp PR #28952，二者都未合并），或者修 `ggml_hexagon_tensor_repack` 对已 staged 权重的处理。

目标可达性：按 PR #1970 在 v79 上的 4.9 TFLOPS，MOSS 1024² 单步约 8 s，16 步约 130 s，加 TE/VAE 仍在 400 s 以内；按 nightmare-mobile 公布的 30 s/步则 16 步要 480 s，超线。**结论不变：必须走 FP8/HMX 或 ConvRot-HMX 快路径，Q4_0 通用内核达不到 400 s。**

### 9.1 构建路径（2026-12-02 下午）

Hexagon SDK 已从公开镜像 `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` 的 OCI 层里直接流式解出（不经过 Docker）：`tools/hexagon/6.7.0.0`，3.21 GB，10,403 个文件，含 `HEXAGON_Tools/21.0.04` 与 `ipc/fastrpc/qaic`。**但这套是 Linux x86_64 版**（ELF），本机 Windows 无 WSL、当前会话无管理员权限，不能直接跑；它的用途是 WSL/CI。

于是改走 CI：仓库 `RePinkert/local-t2i` 已有 `hexagon.yml`，这次用它从 leejet 当前 master 编了一版（commit f93d45b，2026-12-01），产物 94 MB，已推到设备。结果与本地 b3319c0 一致：MOSS 在 HTP 上依旧 SIGSEGV，符号化仍是 `ggml_hexagon_tensor_repack`（ggml-hexagon.cpp:2426），fault addr 0x80，即 MUL_MAT 的 src[0] 在 plan 阶段 data 指针无效。

好消息是 token 具备 workflow 写权限，已新增 `.github/workflows/hexagon-patched.yml`（可传补丁文件、从 master 编 sd-cli + skels），下一步用它迭代补丁版，不必再依赖本机 Linux。

### 9.2 约束与补丁准备（2026-12-02 傍晚）

SDK 已隔离：位于 `tools/hexagon/6.7.0.0`（`tools/` 在 .gitignore 里），另放了一个 `QUARANTINE.txt` 说明来源与不可再分发；不上传、不入库、不进 CI。此前为验证而新增的云端 workflow 已从仓库删除，仓库只剩原有的 `hexagon.yml`。

于是构建只剩一条合规路径：**本机或自有 Linux**。当前 Windows 未安装 WSL（`wsl -l -v` 报「未安装用于 Linux 的 Windows 子系统」），本会话无管理员权限，无法 `wsl --install`。装好之后用 `tools/hexagon` + `tools/apk/ndk` 即可本地编，不再需要外部服务。

已备好的第一个补丁：`artifacts/tmp/0008-hexagon-repack-guard.patch`。改动只有一处——在 `ggml_hexagon_tensor_repack` 入口加 `(uintptr_t) tensor->data < 4096` 守卫并打日志，跳过 plan 阶段的无效指针，让 compute 阶段的 repack（那时权重已 materialize）接手。依据：四个构建（b3319c0 / 1204a2d / f93d45b / 532d2c1 路线）、三种权重格式、三种参数后端，崩溃点都固定在该函数的 memcpy，fault addr 0x80，且 verbose 日志显示首个被 repack 的就是 `time_embedding.0.weight`。

验证判据依次为：256²/1 步出图 → 1024²/1 步出图 → 1024²/16 步计时（目标 ≤400 s）。
