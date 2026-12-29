# `local-t2i` 交接文档（2026-12-28，DSH 接手轮）

> 状态：**FHD 画质已验证；≤300 s 未达成**。3 条 prompt 的 FHD 验收 `total_ms` 为 441–518 s，画质均合格。本轮因 K/V 池化实验画质回退触发用户设定的停止规则，已停在可回退状态。
> 本地 commit：`b32387e`（Phase 1 画质修复）、`8f2ab58`（Step 2.1 线程池 + 8 slot attention）、`188b1ce`（本文件）、`8f2ece7` 与回退 `53066e7`（softmax 线程数实验）。未 tag、未 push。
> 手机安装的 APK = `8f2ab58` 构建，出图与 Phase 1 逐像素一致。

## 1. 目标与约束（沿用上一轮，用户已确认）

- 真机 REDMI K80 Ultra（MT6991，序列号 `HYWGSOFQDU9HBY8T`）上，`C:\Users\28174\Downloads\prompt.txt` 的 3 条 prompt 直出 `1088×1920` FHD，`steps=8`、`cfg=1.0`、`seed=42`、`moss_accel_default` ON，`trace.json` 的 `total_ms ≤ 300000`，目检无显著美学损失。
- 本轮用户补充：开启加速 LoRA 且无显著美学损失的前提下允许减计算量手段（4-of-8 步缓存、块稀疏 attention、末段 attention 复用）；预算 2 小时；连续 2 轮进展 <5% 或任何画质回退立即停下汇报；允许本地 commit（不 tag、不 push）；范围为速度 + 3 prompt 验收。
- 红线：零注释、`vk/*.java` 禁 Lambda、`CPU_ALLOWED=false`、禁超分、保留步数预设、不 root/不重启/不卸载/不清数据、不 push。
- 用户 2026-12-28 追加：出现显著画质劣化的手段一律否决（用户指出的劣化样例是 K/V 池化的 640 出图）；当前只接受与 Phase 1 出图一致的结果。

## 2. 已验证状态

### 2.1 Phase 1（上一线程，commit `b32387e`）

- 根因：线性层按 chunk 共用一个激活 scale，被 outlier token 压垮；改为 per-token 动态 INT8 激活量化后，384 / 640 / FHD 与 Vulkan 对照一致。
- 证据：`C:\Users\28174\.gemini\antigravity\brain\5bbfed20-f695-48df-8df3-44fe57b477aa\scratch\goal_fhd_v2\p1_pertok_*`；FHD Prompt #2 `dit_ms=477165`、`vae_ms=28330`（该次 TE 因息屏卡在第 3 个 chunk 记了 639 s）。

### 2.2 Step 2.1（本轮，commit `8f2ab58`）

`at2i_fast_dit.cpp`：常驻 ThreadPool（10 线程）、attention 8 slot 状态机（4 NPU 线程 + 6 CPU 线程）、`m_img` 恢复 1024、删除热路径诊断扫描。`VkPipeline.java`：tokenizer 缓存不再每次释放。

| 配置 | total_ms | te_ms | dit_ms | vae_ms | 与 Phase 1 出图 |
|---|---|---|---|---|---|
| 384×672 4 步 | 82,424 | 24,084 | 45,872 | 5,545 | 逐像素一致 |
| 640×1280 4 步 | 151,462 | 24,466 | 108,693 | 11,318 | 逐像素一致 |
| FHD 8 步 Prompt #2 | 485,588 | 23,975 | 422,307 | 32,780 | 逐像素一致 |

FHD 每 pass：76.2 / 83.9 / 81.0 / 81.7 / 84.4 s；linear 22.5–23.9 s；attention 48.5–56.7 s；elem 3.9–4.5 s；起跑 35.9 °C、结束 41.4 °C。

### 2.3 三 prompt FHD 验收（`8f2ab58` 构建）

| Prompt | pos_tokens | total_ms | te_ms | dit_ms | vae_ms | 起跑 / 结束温度 | 目检 |
|---|---|---|---|---|---|---|---|
| #1 雪狼与红斗篷女子 | 384 | 518,265 | 25,591 | 458,603 | 32,461 | 37.6 / 42.8 °C | 毛发、红斗篷清晰，无糊化 |
| #2 水墨少女 | 87 | 501,549 | 24,314 | 443,364 | 32,260 | 37.8 / 42.7 °C | 与 Phase 1 出图逐像素一致 |
| #3 双重曝光瑞士风景 | 247 | 441,376 | 24,980 | 382,090 | 32,793 | 37.8 / 43.1 °C | 山体、面部、路面清晰 |

结论：3 条 prompt 画质均合格，但 `total_ms` 441–518 s，全部超出 ≤300 s。Prompt #2 与前两次同配置运行逐像素一致，计时 485.6 s 与 501.5 s 相差 3.3%（与起跑温度相关）。证据：`artifacts\experiments\dsh_final_fhd_p{1,2,3}`。

## 3. 关键发现：重叠 CPU softmax 会让 NPU 变慢

- Phase 1 锁步：4 个 worker 同步做 QKT → softmax → PV，NPU 满速约 25 s、CPU softmax 约 23 s，墙钟约 49 s；后两个 pass 因发热降频到 63–74 s。
- Step 2.1 解耦后：NPU 持续满载，但每次调用时间涨到约 1.75 倍（QKT 线程累计 48.5 s → 81.8–96.4 s），墙钟 46–54 s，没有变快；只是消除了后两个 pass 的降频。
- 结论：CPU 满载时 NPU 拿不到满功耗/带宽，**继续重叠没有收益**；FHD 下 attention 是 NPU 瓶颈，softmax 线程 6 → 4 也没有收益（494.9 s 对 485.6 s）。分相调度只是把 softmax 时间（8 线程约 16 s/pass）加到 NPU 满速时间（约 25 s）上，attention 约 40 s，与现在 42–48 s 接近。**零画质损失的现实下限约 330–350 s**；≤300 s 需要减 NPU 计算量（已被否决）或换计算路径。
- 预算：attention NPU 满速约 25–28 s/pass、linear 约 23 s、elem 约 4 s，理想 pass 52–55 s；5 pass 约 260–275 s，加 TE 24 s、VAE 28–33 s 后约 312–330 s。要 ≤300 s 必须再减一个 pass 或减 attention 计算量。
- 三 prompt 的 NPU 单次调用时间相差约 25%（Prompt #3 的 QKT 线程累计 68–80 s，Prompt #1/#2 为 91–104 s），形状完全相同；同期 softmax 线程累计 Prompt #3 反而最长（130–135 s）。推测 softmax 线程落在大核时挤占了 NPU 的功耗预算，下一轮先测把 softmax 线程绑到小核的效果（零画质损失）。

## 4. 本轮实验（未进版本库）

| 实验（640×1280，8 步） | total_ms | 结论 |
|---|---|---|
| 5-of-8 基线 | 203,298 | 对照 |
| 4-of-8（复用 si=1,3,5,7） | 172,624（640）/ 364,351（FHD） | 640 快 15%，FHD 比 5-of-8 的 485,588 快 25%；与 5-of-8 出图 MAE 15.1 / PSNR 20.6 dB，目检干净、眼睛略软，待用户判定 |
| 4-of-8 + K/V 2× 池化 | 150,347 | attention 11.4 → 6.7 s/pass，但**面部糊化，判为显著美学损失，已回退** |
| softmax 线程 6 → 4 | 191,871 | 640 快 5.6%、出图逐像素一致；FHD 494,861 ms 对 485,588 ms 无收益，已回退（`8f2ece7` / `53066e7`） |

- 4-of-8 只需改 `VkPipeline.java` 一行（`(si == 1 || si == 3 || si == 5 || si == 7)`）；FHD 实测 364,351 ms（4 个 pass 各 71–74 s）。用户 2026-12-28 确认其指出的「显著劣化」是池化那张；FHD 样张在 `artifacts\experiments\dsh_a_fhd_p2\output.png`，待用户判定。
- 池化代码已从工作树移除。思路是 K/V 相邻图像 token 两两平均（键数 `hw/2 + text`），`n_tiles` / `kt` 按池化后长度重算。
- softmax 线程数实验：`kCpuAttnThreads` 6 → 4（commit `8f2ece7`），FHD 复测无收益后由 `53066e7` 回退。证据：`artifacts\experiments\dsh_c_640_s8`、`dsh_c_fhd_p2`。
- 证据：`artifacts\experiments\dsh_*`。

## 5. 下一轮建议（按优先级）

1. softmax 提速是唯一零损的 attention 杠杆：改 FP16 NEON exp、合并三遍遍历，目标线程累计 125 s → 60 s 以内；线程数保持 6。
2. TE 两个 chunk 并行（预计 −10 s）；VAE worker 3–4（预计 −5–10 s）。
3. 1–2 落地后估算：5 × (23 + 35 + 4) + 14 + 20 ≈ 324 s；若 4-of-8 获用户接受，实测已是 364 s，再加 1–2 可到约 310 s。
4. 若必须 ≤300 s，只能换计算路径（例如把部分 attention 卸载到 Vulkan compute），或重新讨论画质边界。
5. 仍未实测：LoRA 主动自编译（`scheduleW8CompileIfNeeded`）、LoRA OFF 与 384 回归。

## 6. 设备与环境

- ADB：`tools\platform-tools\adb.exe`；每次调用前设 `$env:ADB_VENDOR_KEYS = "C:\Users\28174\.android\adbkey;c:\Yet\Playground\local-t2i\artifacts\adbhome\.android\adbkey.project"`。
- 长测前 `svc power stayon usb; input keyevent KEYCODE_WAKEUP`。计时受机身温度影响明显（640 在 41 °C 起跑比 31 °C 起跑每 pass 慢约 4 s），建议起跑前 < 38 °C。
- 手机缓存保留：`dit_w8.bin`（4.76 GB）+ sig、LoRA、VAE pte、各 tier 块。
- 本轮收尾（2026-12-28）：已删除 `/data/local/tmp/goal_bench`、`stay_on_while_plugged_in=0`、`adb forward --remove-all`、`adb kill-server`；手机编译缓存保留，App 保持安装（`8f2ab58` 构建）。
- 测试脚本：`artifacts\tmp\final_accept.ps1`（三 prompt 串行 + 降温）、`artifacts\tmp\collect_latest.py`、`artifacts\tmp\app_query.py`；上一线程的 `phone_job.py` 在 `C:\Users\28174\.gemini\antigravity\brain\5bbfed20-f695-48df-8df3-44fe57b477aa\scratch\goal_fhd_v2`。

## 7. 框架调研（2026-12-28）

- **同款模型在骁龙 NPU 上已有现成引擎**：[nightmare-mobile](https://github.com/AbrahamPaulJ/nightmare-mobile)（CC BY-NC 4.0）在 Galaxy S25 Ultra 上跑 MOSS-Image 8 步 1024×1024 约 46 s、4 步约 29 s；DiT 引擎是 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) 加 ggml 的 Hexagon（QNN）后端，权重常驻 NPU、算子融合、INT8 矩阵乘。MediaTek 没有 QNN，但对等的是 Neuron Adapter：ailia SDK 的 [Neuron Adapter 后端](https://github.com/ailia-ai/ailia-sdk/blob/bf06f5c56bdde7550e751b293fbe69da69217dce/en/sdk/neuron_adapter.html) 声明支持 MT6991；MediaTek 2026-10 开源了 [ONNX Runtime NeuroPilot EP](https://github.com/onnxruntime/onnxruntime-ep-neuropilot)，已有 [NPU-Image-Studio](https://github.com/kumarsaransh55/NPU-Image-Studio) 在天玑 9400 上跑通 SD1.5 UNet。
- **GPU 侧最有空间**：ggml-vulkan 在 Mali-G925（本机同款 GPU）上关闭 coopmat 后 pp512 从 53.3 提到 125.8 t/s（[llama.cpp #30006](https://github.com/ggml-org/llama.cpp/issues/30006)），约合 2 TFLOPS 批量矩阵乘，是本机 NPU attention 吞吐（约 0.4 T MAC/s）的数倍；[ncnn](https://github.com/Tencent/ncnn/releases) 的 Vulkan 后端已加入 int8 GEMM（integer dot product + cooperative matrix）。stable-diffusion.cpp 可直接导入 MOSS-Image GGUF。
- **GPU int8 在旗舰芯上普遍快过 NPU**：[LiteRT 的 FLUX.2 klein 4B](https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/main/omni/docs/FLUX.2-klein-4B-LiteRT.README.md) 在骁龙 8 Elite Gen 5 上 18 个图全部 GPU 快于 NPU（2–10 倍）；但 LiteRT GPU 走 OpenCL，本机 app 沙箱被 linker namespace 挡住，只能用 Vulkan 路线。
- **算法侧**：TeaCache / Cache-DiT 的自适应步缓存、SageAttention 的 INT8 attention、SpargeAttn / MInference 的块稀疏 attention，论文均称近似无损，可按需移植进现有 fast DiT。
- **结论**：优先做 GPU/NPU 异构（attention 上 GPU、linear 留 NPU），其次把 DiT 换成 Neuron Adapter 静态图；继续调 NNAPI 动态权重路径的空间已经很小。
- **本项目已有 sd-cli Vulkan 运行时与权重**：`artifacts\android-build\sd-cli-arm64-vulkan`（61.6 MB，含 `scripts\patches\0001-vulkan-quantized-matmul-on-this-gpu.patch` 等补丁）、源码 `artifacts\sd-src`（532d2c1 + 本地补丁，含 `examples/matmul-check` 探针）、权重 `models\models\MOSS-Image-SFT-Q4_K.gguf`（3.33 GB，leejet 官方 GGUF）、`Qwen3.5-9B-UD-IQ2_XXS.gguf`、`flux2-vae_small.safetensors`、`tokenizer.json`。
- **上游已原生支持 MOSS-Image**（2026-10-16 Day-0，[docs/models/moss_image.md](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/moss_image.md)）：`sd-cli --diffusion-model … --llm … --vae … --tokenizer … -p … --cfg-scale … -H … -W …`，8 步需要加速 LoRA 时用 `--lora-model-dir`。
- **上一台设备（Adreno 830）上 GPU 路线走不通的原因是 f16**（`fp16: 0`，MOSS DiT 首次 submit 即 device lost，见 `report/spike-gpu-era.md`）。本机 Immortalis-G925 支持 f16，`matmul-check` 探针就是为测 MOSS 形状（k=m=3072、n=256）准备的，其 timing 块在上一台设备上因 `ggml_backend_alloc_ctx_tensors` SIGBUS 挂账。
- **下一步（需用户确认后才动手机）**：把 `sd-cli-arm64-vulkan` 与上述权重推到手机，先跑 `matmul-check` 计时，再跑 640×1280 与 FHD 的 8 步 + 加速 LoRA 端到端计时和出图。
- **宿主侧已备好 GPU 路线测试件**（2026-12-28，未动手机）：`scripts\build-android-vulkan.ps1` 重编成功，产物 `artifacts\android-build\arm64-v8a-vulkan\bin\sd-cli`（326 MB，未 strip）与 `matmul-check`（48.5 MB）。加速 LoRA 已转成 sd.cpp 的 fused-qkv 布局：`artifacts\tmp\moss_accel_default_sdcpp.safetensors`（336 张量，q/k/v 合并为 `proj.qkv` 的 rank 48 块对角，alpha/rank 为 1）。推送与运行脚本：`artifacts\tmp\sdcpp_vulkan_run.ps1`（先 `matmul-check`，再 `sd-cli`，带 `GGML_VK_DISABLE_COOPMAT=1`）。
- **着色器限制**：两个 NDK 自带的 glslc 都是 shaderc 2022.3，不支持 `GL_EXT_integer_dot_product` 与 `GL_KHR_cooperative_matrix`，这次编出的 Vulkan 后端只有 dequant 路径；要走 INT8 MMQ 需要更新的 glslc（Vulkan SDK 或自编 shaderc）。

## 8. 接手轮：K80 Ultra 核心簇调度与 Vulkan 复测（2026-12-28 晚）

### 8.1 结论

- 4-of-8 的替代缓存顺序仍不满足画质门槛：保留第 1、2、5、7 步、跳过第 3、4、6、8 步的 640×1280 结果为 155,625 ms，但相对 5-of-8 的 MAE 9.34、PSNR 22.82 dB，仍明显超出项目容差，未采用；对前两拍速度做线性外推后 MAE 反而升到 10.75。
- sd.cpp Vulkan 单引擎路线不可行：新版 shaderc 已启用 KHR cooperative matrix 与 integer dot，但量化大矩阵仍只有约 58–65 GFLOPS；640×1280 在观察窗口内连第 1 个去噪步都未完成，未得到端到端出图或 trace。
- **保留的零画质损失改动**：NNAPI/CPU attention worker 按 CPU 核心簇绑定，并把 attention 流水线从 8 slot 增到 10 slot，使 6 个 softmax worker 都能被排队。FHD Prompt #2 最终实测 **440,755 ms**（基线 501,549 ms），提速 12.1%，出图与基线逐像素一致；仍高于 300 秒。

### 8.2 最终保留的调度策略

- 运行时读取当前进程允许的 CPU 及各核 `cpuinfo_max_freq`，按最高频与最低频的比例识别大小核；无法识别或只有单簇时不绑定。
- attention 阶段把 4 个 NPU worker 固定到大核簇；softmax 的 6 个 CPU worker 中，前 4 个固定到小核簇，后 2 个固定到大核簇；线程退出该阶段前恢复原 affinity。
- attention 使用 10 个 slot，对应 4 个 NPU worker 与 6 个 softmax worker，消除 8 slot 时 2 个 softmax worker 无任务可接的空转。
- 相对“全部 softmax 都放到小核”，该折中在 FHD 下避免了 CPU softmax 翻倍成为瓶颈；相对不绑定，减少了 CPU softmax 对 NPU 调用的争用。

| 配置 | total_ms | TE | DiT | VAE | 与 5-of-8 基线出图 |
|---|---:|---:|---:|---:|---|
| 640×1280 基线 | 203,298 | 24,069 | 159,411 | 12,912 | 参照 |
| 640×1280 4 小核 + 2 大核 | 179,380 | 24,330 | 142,311 | 11,598 | 逐像素一致 |
| 1088×1920 Prompt #2 基线 | 501,549 | 24,314 | 443,364 | 32,260 | 参照 |
| 1088×1920 4 小核 + 2 大核，固定核号版 | 437,876 | 24,581 | 379,105 | 33,026 | 逐像素一致 |
| 1088×1920 4 小核 + 2 大核、8 slot，按频率识别版 | 446,244 | 25,249 | 381,623 | 33,091 | 逐像素一致 |
| 1088×1920 4 小核 + 2 大核、10 slot，最终版 | 440,755 | 24,533 | 381,465 | 33,521 | 逐像素一致 |

证据：`artifacts\experiments\dsh_f_affinity_4l2b_640_p2`、`dsh_l_slots10_640_p2`、`dsh_h_affinity_4l2b_fhd_p2`、`dsh_p_affinity_final_fhd_p2`、`dsh_s_slots10_final_fhd_p2`；对应基线为 `dsh_s21_640_s8_ref` 与 `dsh_final_fhd_p2`。

### 8.3 调度与复用实验结论

| 实验 | 结果 | 结论 |
|---|---|---|
| 6 个 softmax 线程全部固定到小核 | 640 快 8.2%；FHD 526,273 ms，比基线慢 4.9% | FHD 小核算力成为瓶颈，否决 |
| 6 个 NPU worker + 4 个 CPU worker，10 slot | 640×1280 190,339 ms，attention 与 4 worker 相当 | 未提高 NPU 并发，否决 |
| 10 slot、仍为 4 NPU + 6 CPU | 640 176,391 ms；最终版 FHD 440,755 ms，对比 8 slot 的 446,244 ms 再省 1.2% | 保留，像素一致 |
| VAE worker 2 → 4 | FHD 439,669 ms、VAE 33,026 → 34,103 ms | 更慢，恢复 2 worker |
| attention tile 上限 2880/2304 → 4160 | 640×1280 190,376 ms，且与基线 MAE 39.20 | 数值结果明显变化，否决并恢复 |
| 仅将查询块 mq 从约 2112 放大到 4160，键块上限仍 2880 | 640 attention 变快且像素一致；FHD 466,720 ms，QKT 反而变慢 | 640 与 FHD 收益相反，否决并恢复 |
| 4-of-8 替代顺序（跳过第 3、4、6、8 步） | 640×1280 155,625 ms，MAE 9.34 | 速度更快但画质未达门槛，未采用 |

### 8.4 Vulkan 探针与端到端结果

- K80 Ultra 设备：`Mali-G925-Immortalis MC12`，`uma: 1`、`fp16: 1`、`bf16: 0`、`warp size: 16`、`shared memory: 32768`。
- 用 NDK 旧 glslc 的二进制报告 `int dot: 0`、`matrix cores: none`；使用官方 shaderc `2026.5-dev` 重编后报告 `int dot: 1`、`matrix cores: KHR_coopmat`，并识别到 `VK_KHR_cooperative_matrix`、`VK_KHR_shader_integer_dot_product`。
- 大矩阵 k=m=3072、n=4096 的实测（GFLOPS）：

| 权重/激活 | 旧 Vulkan | 新 Vulkan（KHR coopmat） | CPU |
|---|---:|---:|---:|
| Q4_K | 38.4 | 58.2 | 81.3 |
| Q8_0 | — | 64.4 | 90.1 |
| Q4_0 | — | 59.6 | 68.9 |
| F16 | — | 56.1 | 41.0 |

- 新二进制 `--list-devices` 已确认 Vulkan0 启用 matrix cores/int dot，但微基准与 CPU 同量级，远低于现有 NNAPI linear 的有效吞吐。推理日志显示 TE 可在 GPU 完成（Vulkan TE 32.587 s；CPU TE 17.632 s），随后进入第 1 个去噪步，但观察窗口内未完成，无法给出端到端耗时。
- 主机侧新工具与日志：`artifacts\tmp\shaderc-win64-20261028\`、`artifacts\tmp\matmul_timing_cm2_k80.log`、`artifacts\tmp\sdcpp_cm_te_cpu_640_p2.log`。`artifacts\sd-src` 本地包含 matmul 探针扩展及禁用 NV coopmat2 的临时构建开关，均未进入主仓库。

### 8.5 校验与环境收尾

- 静态检查通过；Git Bash 入 PATH 后单元测试 291 passed、9 skipped。
- 最终调试 APK 已安装到手机；`/data/local/tmp/sdcpp` 保留 7.2 GB 测试件，`/data/local/tmp` 剩余约 71 GB。测试结束已停止 sd-cli，屏幕保持策略恢复为未强制常亮。
- 未完成三 prompt FHD 验收，也未达到 300 秒；下一步需要减少计算量且不造成可见退化，或切换到效率显著更高的后端。

### 8.6 第三轮补测

- 强制 `useFastDit=false`，使用包内已有的 ExecuTorch Vulkan 分片与 `w4a8_g128_lora` 覆盖片跑 640×1280 Prompt #2：能正常开始，但数分钟内只推进到第 3 个去噪步，未完成 8 步，也没有生成可验收 trace；明显慢于 176 秒级别的 NNAPI fast DiT，包内 Vulkan 引擎不是可用替代。
- 把 softmax 的 4 小核 + 2 大核改成 5 小核 + 1 大核，640×1280 为 183,064 ms（对照 10 slot 的 176,391 ms），attention 7.99–8.29 s/pass，对照 7.54–7.77 s/pass，出图逐像素一致；更慢，恢复 4 小核 + 2 大核。
- 当前源码、设备安装 APK 与此前的最好结果一致：`35db25a`，10 slot + 4 小核 + 2 大核 + 频率识别大小核。

### 8.7 末段 attention 复用实验

- 在 10 slot、4 小核 + 2 大核调度上，对最后 16 层缓存 attention 残差：第 1、3 个计算步完整刷新缓存，第 2、5、7 个计算步复用缓存；其余 26 层、全部 MLP、步数与采样设置保持完整计算。
- 640×1280 Prompt #2：total 176,391 → 157,979 ms，DiT 139,144 → 120,884 ms；复用的计算步里 attention 约 7.6 → 4.6 s。
- 画质明显退化：相对 5-of-8 的 MAE 16.01、PSNR 18.65 dB；目检面部与发丝整体糊化、眼部结构丢失，严重于此前 4-of-8 的退化。该分支按“可见退化立即停止”规则终止，未进入 FHD，源码已回退。
- 证据：`artifacts\experiments\dsh_v_attnreuse16_640_p2`。
- 至此，4-of-8 缓存、末段 attention 复用、GPU/sd.cpp、包内 ExecuTorch Vulkan、以及全部零退化线程/分块/亲和调度都已给出实测边界。当前约束下最佳仍是 FHD Prompt #2 440,755 ms，距 300 秒差约 140.8 秒；任何进一步达标都需要新后端实现或放宽画质/步数约束。

### 8.8 ORT NeuroPilot EP 设备端验证（2026-12-29）

- 目标：不依赖 Linux 主机，验证 ONNX Runtime 的 MediaTek NeuroPilot 插件 EP 能否作为 MOSS 的替代子图后端。使用官方 `onnxruntime-ep-neuropilot v0.4.0` Android arm64 发布件和 `onnxruntime-android 1.24.3`，在 Windows 用 NDK r29 编译独立探针。
- 设备成功加载系统 `libneuronusdk_adapter.mtk.so`（Neuron API `8.2.31`），识别 `mtk-gpu`、`mtk-dsp`、`mtk-mdla`，注册出 `NeuroPilotExecutionProvider`。探针只选择 NeuroPilot 设备，并设置 `session.disable_cpu_ep_fallback=1`、`NEURON_FLAG_CPU_DISABLED=1`；`NEURON_FLAG_MDLA_ONLY=1` 时仍可执行。
- **已验证 FP16 MatMul 在 NPU 上正确执行**：
  - `[1024,3072] × [3072,3072]` 常量权重：`1,024×3,072` 个输出的有限值为 `3,145,728/3,145,728`，单会话 `Run` 平均 **19.72 ms**（约 0.98 TFLOPS）；
  - 运行时 B 的 `[1,1024] × [1024,64]` 与常量 B 的 `[1,1024] × [1024,1024]` 均与 CPU 参考输出和 checksum 一致；
  - `QKT`（`[1,2112,128]×[1,128,2752]`）单会话 **3.43 ms**，`PV`（`[1,2112,2752]×[1,2752,128]`）**3.85 ms**；
  - Q→K→Softmax→V 融合的 3 节点 attention tile 全部被 NPU 认领（`partitions=1`、`supported_nodes=3/3`），单会话 **5.68 ms**，输出 `270,336/270,336` 有限。
- 多会话并发：1 会话约 6.10 ms/run，2 会话有效 **3.22 ms/run**，4 会话有效 **3.11 ms/run**，吞吐在 2 个会话后饱和（约 310–321 run/s）。按当前 NNAPI trace 的 288 个 tile/层、42 层/ pass 和约 38.5 s attention core/pass 计算，现有自研流水线约为 **314 tile/s**；因此 ORT 融合 attention 的硬件吞吐与现有 NNAPI 基本相同，**不能据此预期整体提速**。
- 探针初期曾出现输出全 `inf`；定位为探针用 `Ort::Float16_t(float)` 转换输入时得到异常值，改为预生成 FP16 bit pattern 后 CPU 与 NPU 输出都正确，不能把该现象归为设备或 EP 失败。
- 量化边界：用 `QuantizeLinear → QLinearMatMul → DequantizeLinear` 构造的 int8 图在此构建上得到 `partitions=0`，不会被该 EP 认领；源码中的 `MatMulNBits` builder 实际在模型构建阶段将 INT4 权重反量化成 FP32，再由 MDLA 内部 FP16 计算，并非真正的 INT4 NPU 矩阵乘。因此目前只证明 FP16 路径可用，尚未证明 ORT EP 的量化路径能胜过现有 W4A8 NNAPI。
- 证据与探针：`artifacts\tmp\ort_neuropilot\`（`probe.cpp`、`probe2.cpp`、`probe_mt.cpp`、对应 `.onnx`、`probe_*` 日志）；探针和运行库只放在 `/data/local/tmp/ort_neuro*`，尚未进入 APK 或源码。
- 结论：ORT EP 是一个真实可用的 NPU-only 子图执行候选，但当前硬件上的有效算力已被现有 NNAPI fast DiT 基本占满；用它替换 attention 不会自动降低 440.755 s 的总耗时。下一步只有在做到真实 INT8/INT4 NPU 计算、减少总计算量，或得到新的硬件调度路径时才有望冲击 300 s。
