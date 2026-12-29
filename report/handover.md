# `local-t2i` 交接文档（2026-12-29，收束版）

> 状态：**目标未达成，自主目标已标记 blocked**。FHD 画质合格；最佳零画质退化结果更新为 **FHD Prompt #2 `total_ms=411,594`**（提交 `27b8a46`，相对上一版 440,755 ms 降 6.6%），距 300 秒仍差 **111,594 ms**。2026-12-29 的 80 分钟运行时迭代见第 10 节。
> 当前工作树干净；核心代码提交为 `4678d69`、`35db25a`、`27b8a46`，之后只有 `report/` 的文档提交。未 tag、未 push。
> 设备：REDMI K80 Ultra，MT6991，Mali-G925-Immortalis MC12，16 GB 内存，Android 17。应用 `com.at2i.node` 仍安装，`versionName=3.1.0`，安装包对应含 10-slot 与亲和调度的最佳调试版；数据和模型缓存未清。

## 1. 目标、验收与新增约束

- 真机对 `C:\Users\28174\Downloads\prompt.txt` 的 3 条 prompt 直出 FHD `1088×1920`：MOSS-Image、`steps=8`、`cfg=1.0`、`seed=42`、`moss_accel_default` 开启，三条均要求 `trace.json` 的 `total_ms ≤ 300000`。
- 美学以用户提供的三张参考样张为准：雪地黑狼与红斗篷女子、故障风黑发少女、瑞士山景双曝光。不得出现 4-of-8 那种可见的五官、发丝、结构软化；`5-of-8` 是可接受的质量下限。
- 4-of-8 已明确否决。后续任何加速手段一旦出现可见退化，立即停止该分支。
- 用户追加约束：**不提供 Linux x86_64 主机**；允许 LiteRT NeuroPilot；接受设备端 ORT NeuroPilot EP 子图验证；**继续坚持参考样张方向的美学与质量**，不放宽画质。最终路径仍须落入 APK。
- 操作红线：禁 root、解锁、刷机、重启、卸载、清数据、改系统设置、CPU 回退、超分、push、tag。允许本地 commit、推送测试件、安装 APK。生成期任何 CPU/混合回退都按失败处理，`CPU_ALLOWED=false`。

## 2. 已保留并提交的实现

### 2.1 CPU/NPU 核心簇亲和（`4678d69`）

- 文件：`src/apk/node/jni/at2i_fast_dit.cpp`。
- 运行时读取当前进程允许的 CPU 与各核 `cpuinfo_max_freq`，以最低/最高频率识别低频簇与高频簇；无法识别、单簇或读取失败时不绑定。
- 在 attention 阶段：4 个 NPU worker 固定到高频簇；6 个 softmax worker 中前 4 个固定到低频簇、后 2 个固定到高频簇；离开该阶段时恢复线程原 affinity。
- 目标是减少 CPU softmax 对 NPU 调度的争用，同时避免把全部 softmax 压到低频簇后成为 FHD 瓶颈。设备拓扑实际是 **4×Cortex-A720（2.4 GHz）+ 3×Cortex-X4（3.3 GHz）+ 1×Cortex-X925（3.73 GHz）**，不是传统 4+4 大小核；代码把 cpu0–3 划入低频簇、cpu4–7 划入高频簇。

### 2.2 attention 10-slot 流水线（`35db25a`）

- 文件：`src/apk/node/jni/at2i_fast_dit.cpp`，`FastDitCtx::kThreads` 由 8 改为 10。
- 保持 4 个 NPU worker + 6 个 CPU softmax worker；10 个 slot 让 6 个 CPU worker 都能被排队，不再在 8-slot 时让 2 个 CPU worker 空转。
- 图像内容、采样、量化、缓存步选择均未改；像素与基线逐像素一致。

### 2.3 当前代码状态

- `src/apk/node/com/at2i/node/vk/VkPipeline.java` 为原始 5-of-8 逻辑，仅执行步 1、2、3、5、7；第 4、6、8 步复用上一预测。未保留 4-of-8、注意力复用、VAE worker 4、查询块 `mq` 变动等实验代码。
- `scripts/build-android-vulkan.ps1` 未提交修改，已恢复原状。
- 校验：`python scripts/check.py` 通过；`python -m pytest -q tests` 为 **291 passed、9 skipped**（需把 Git Bash 加入 PATH；否则可能因环境找不到可用 `bash` 报 1 项失败）。
- 构建命令：`powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-apk.ps1 -Debug`，输出 `artifacts\at2i.apk`。

## 3. 已实测的最佳结果

| 场景 | 5-of-8 基线 | 最终实现 | 提速 | 成图 |
|---|---:|---:|---:|---|
| 640×1280 Prompt #2 | 203,298 ms | **176,391 ms** | 13.2% | 与基线逐像素一致 |
| 1088×1920 Prompt #2 | 501,549 ms | **440,755 ms** | 12.1% | 与基线逐像素一致 |
| 1088×1920 Prompt #2（2026-12-29 运行时迭代） | 440,755 ms | **411,594 ms** | 6.6% | 与上一版逐字节一致 |

- FHD 最终分项：TE 24,533 ms、DiT 381,465 ms、VAE 33,521 ms；DiT 内 linear 约 140.44 s、attention 约 204.96 s、elem 约 19.96 s。首步在 pass 外约 10.7 s，含首次 NNAPI 编译与约 600 MB 向量分配。
- 证据：`artifacts\experiments\dsh_s_slots10_final_fhd_p2`、`dsh_l_slots10_640_p2`；基线：`dsh_final_fhd_p2`、`dsh_s21_640_s8_ref`。
- 三 prompt 现状：Prompt #1 基线 518,265 ms、#2 基线 501,549 ms、#3 基线 441,376 ms；只有 #2 做过优化后 FHD 复测。三条均未完成 300 秒验收。

## 4. 已否决的方向（不要重复）

| 实验 | 观测 | 结论 |
|---|---|---|
| 4-of-8 缓存（步 1、3、5、7） | 640 172,624 ms；FHD 364,351 ms；FHD MAE 15.095、PSNR 20.587 dB | 用户否决 |
| 4-of-8 替代顺序（跳过 3、4、6、8） | 640 155,625 ms；MAE 9.336、PSNR 22.823 dB | 画质不达标 |
| 前两拍速度线性外推 | 640 153,500 ms；MAE 10.748 | 更差 |
| K/V 2× 池化 | 640 150,347 ms；面部明显糊化 | 否决并移除 |
| 末段 16 层 attention 残差复用 | 640 157,979 ms；MAE 16.008、PSNR 18.65 dB，整体糊化 | 触发退化停止线，已回退 |
| 10 slot 换成 6 NPU + 4 CPU | 640 190,339 ms | 无并发收益 |
| 6 个 softmax 全固定到低频簇 | FHD 526,273 ms（比基线慢） | 小簇算力瓶颈 |
| 5 低频核 + 1 高频核 | 640 183,064 ms | 比 4+2 更慢 |
| VAE worker 2 → 4 | VAE 33,026 → 34,103 ms | 更慢 |
| 仅把查询块 `mq` 放大到 4160 | FHD 466,720 ms，QKT 变慢 | 640/FHD 收益相反，恢复 |
| 键块与查询块都放大到 4160 | 640 190,376 ms，且输出 MAE 39.20 | 数值改变，恢复 |
| 线性 `m_img` 放大到 2048/832 | FHD 475,766 ms；linear 降约 6 s/pass，但 attention 由约 36 s/pass 涨到 53 s/pass | 像素一致但整体慢 35,011 ms，撤回 |
| QK 预处理与 K/V 线性投影重叠 | FHD 449,218 ms；前两 pass 约省 1.6 s，后三 pass linear 受线程争用与温升反超 | 像素一致但整体慢 8,463 ms，撤回 |

## 5. 后端调研与实测边界

### 5.1 sd.cpp Vulkan / GPU

- 新 shaderc 重编后，`GGML_VK_DISABLE_COOPMAT=1` 时 Q4_K 大矩阵约 **297 GFLOPS**、Q4_0 约 195、Q8_0 约 117、F16 约 58；开启 KHR cooperative matrix 时反而只有约 58–65 GFLOPS。之前“sd.cpp Vulkan 只有 56–65 GFLOPS”的负面结论部分来自 Mali-G925 的 coopmat 路径；llama.cpp #30006 在同款 GPU 上也报告 coopmat 使 prefill 慢约 2.4×，ncnn #7241 报告该 GPU 上 coopmat 的 int8 GEMM 结果错误。
- 即使关闭 coopmat，FHD 的 F16 attention 和整图仍不现实；640×1280 实测在观察窗口内未跑完第 1 个去噪步，未得到端到端出图或 trace。
- 包内已有 ExecuTorch Vulkan 分片引擎（强制 `useFastDit=false`、LoRA overlay）在 640×1280 数分钟内只推进到第 3 个去噪步，未完成 8 步，也明确慢于 NNAPI。
- **结论**：GPU 可重测的是单算子/混合 attention 的潜力，不是整图替代路线。不要再次把未优化 coopmat 数据当最终 GPU 结论，也不要重复整套 sd.cpp/ExecuTorch 端到端。

### 5.2 ORT NeuroPilot EP（设备端已跑通，但无吞吐优势）

- 使用 `onnxruntime-ep-neuropilot v0.4.0` Android arm64 预编译库 + `onnxruntime-android 1.24.3` AAR，在 Windows 用 NDK r29 编译探针。设备加载系统 `libneuronusdk_adapter.mtk.so`，Neuron API **8.2.31**，识别 `mtk-gpu`、`mtk-dsp`、`mtk-mdla`，得到 `NeuroPilotExecutionProvider`。
- 只选 NeuroPilot 设备并设置 `session.disable_cpu_ep_fallback=1`、`NEURON_FLAG_CPU_DISABLED=1`；`NEURON_FLAG_MDLA_ONLY=1` 也可执行。FP16 MatMul（常量 B、运行时 B）输出与 CPU 参考和 checksum 一致；注：首版探针因 `Ort::Float16_t(float)` 在本机转换异常得到 `inf`，改为预生成 FP16 bit pattern 后正常，设备/EP 本身无此故障。
- 实测（单会话，`Run` 含主机输入输出搬运）：
  - FP16 `[1024,3072]×[3072,3072]` 线性：**19.72 ms**，约 0.98 TFLOPS；
  - `QKT` `[1,2112,128]×[1,128,2752]`：3.43 ms；`PV` `[1,2112,2752]×[1,2752,128]`：3.85 ms；
  - 融合 `QK→Softmax→PV` 三节点 attention tile 全部由 NPU 认领（`partitions=1`、`supported_nodes=3/3`）：单会话 **5.68 ms**。
- 多独立 session 并发（每线程一个 session）：1 会话约 6.10 ms/run，2 会话有效 **3.22 ms/run**，4 会话有效 **3.11 ms/run**，吞吐在 2 会话后饱和，约 310–321 run/s。按当前 NNAPI trace 的 288 个 tile/层、42 层/pass 和 38.54 s attention core/pass 计算，现有自研流水线约 **314 tile/s**；二者相同。
- 量化边界：`QuantizeLinear → QLinearMatMul → DequantizeLinear` int8 图在该 EP 上 `partitions=0`、不会被认领；源码中的 `MatMulNBits` builder 会在构建阶段把 INT4 权重反量化成 FP32，再走 MDLA 内部 FP16 计算，不是真 INT4 NPU 矩阵乘。未证明 ORT 量化路径能胜过现有 W4A8 NNAPI。
- **结论**：ORT EP 可做 NPU-only 子图执行，但当前已验证 FP16 路径在 attention 上仅与自研 NNAPI 吞吐持平、线性层更慢，不能作为 300 秒的现成解。

### 5.3 ARM / MediaTek 框架结论（2026-12 调研）

- **LiteRT NeuroPilot**：Google 官方支持 MT6991，AOT/JIT、C++/Kotlin、AHardwareBuffer 零拷贝；LiteRT Torch Generative API 已覆盖 text-to-image diffusion。它是若有 Linux 编译环境时最值得验证的路线。公开工具链风险：issue #6462（公开 AOT 缺少约 19 个 MDLA 优化 flags，有约 153× 差距报告）、#7603（per-channel 量化在 MT6991 AOT 被拒）、#13391（2.5.0 路径问题）。本机无 WSL/Docker，用户也明确不能提供 Linux 主机，故在当前约束下不可推进。
- **NeuronAdapter 直连 / 多 MDLA**：理论上限高，设备已有 runtime/`adapter.9/10`，但需要 MediaTek SDK 和 Linux 主机编译器；公开同 SoC 扩散结果来自低可信度自报，须先做单算子/单 block 验证。
- **ExecuTorch MediaTek**：官方支持 D9300/D9400，量化 A16W8/A8W8 等，但需 Linux + NeuroPilot Express SDK，且无公开 DiT 端到端数据，优先级低。
- **CPU（KleidiAI/XNNPACK/ACL/MNN）**：设备支持 SVE/SVE2、i8mm、dotprod、bf16，不支持 SME/SME2；CPU 整图仅线性层粗算约需数小时，只能做算子/softmax 辅助，不能承载 5B DiT。
- **孤立 GPU（sd.cpp/ExecuTorch）**：当前实测不够；若将来继续 GPU，需先做小尺寸 Int8/FP16 attention 或线性层微基准，再评估异构。

## 6. 为什么利用率看起来没拉满

- 上一版 FHD trace（`dsh_s_slots10_final_fhd_p2`）的 denoise 阶段 `cpu_total_pct` 均值约 **46.3%**、最大 **58%**；只有 6 个 softmax CPU worker，8 核平均上限约 75%。`gpu_load_pct` 全为 `-1`，设备没有免 root 的 NPU/GPU 负载读数。
- `compute_duty_cycle_pct≈96.9%` 不是硬件利用率，而是 `ditForwardSumMs / ditMs`（`VkPipeline.java` 约 820 行）。不要把 CPU 低占用误判为 NPU/GPU 空闲。
- 当前 attention 4 个 NPU worker 的槽位占用约 90%，6 个 softmax worker 平均约 4.17/6；端到端即使假设 linear 阶段 NPU 全忙，NPU 忙时上限也约 71%。空闲来自跨阶段/跨层依赖、NNAPI 调用碎片化（每层 576 次 attention NPU 调用）、TE/VAE 与 elementwise 阶段 NPU 无事可做，以及只有部分线程参与。
- 后续若继续，先补可观测性：保留每核/进程 CPU、频率、`thermalservice` 的 CPU/GPU/NPU/SOC 温度，并给 `FcDynOp::run`、attention 等待和 linear 阶段加细粒度计时。当前 trace 只有 8 核全系统平均 CPU、电池侧功率、电池温度；GPU/NPU 硬件负载、SoC 结温和单核频率不可免 root 获取。

## 7. 阻塞与继续条件

当前约束下目标 **blocked**，不是“300 秒已完成”。确凿事实是：

- 最佳零画质退化 = **FHD Prompt #2 411,594 ms**，仍差 111,594 ms；
- 所有已验证零退化优化合计只有约 12%–13%；
- 能继续砍计算量的 4-of-8、attention 复用等都出现可见退化；
- NNAPI、ORT NeuroPilot FP16 融合 attention、GPU 微基准都在同一吞吐量级（attention 约 310–314 tile/s 或等效）；仅靠换框架不会提速；
- 用户不提供 Linux 主机，公开 LiteRT/NeuroPilot AOT 与 MediaTek 编译链不可用。

要继续，至少需要用户满足以下之一：

1. 提供 Linux x86_64 环境（WSL2/Docker/远程主机）或预编译的 MT6991 NPU 产物，用于 LiteRT/Neuron SDK 路线；
2. 放宽画质、步数、LoRA 或 300 秒硬指标中的至少一项；
3. 接受当前 411,594 ms 的最佳零退化版本并收束。

若拿到 Linux，优先顺序是：LiteRT NeuroPilot Torch t2i 导出（先单 DiT block，FP16-safe 归一化，AOT/JIT 对比、审计 CPU/GPU 回退）→ 真实 INT8/INT4 路径单 block 吞吐 → 再谈整图接入 APK。不要把已达成的 ORT EP 功能可用性误当成性能收益。

## 8. 设备、环境与清理状态

- ADB：`tools\platform-tools\adb.exe`；序列号 `HYWGSOFQDU9HBY8T`。ADB 调用前需设置：
  `ADB_VENDOR_KEYS=C:\Users\28174\.android\adbkey;c:\Yet\Playground\local-t2i\artifacts\adbhome\.android\adbkey.project`；所有 adb 调用需带超时。
- 设备当前：`com.at2i.node` 仍安装（versionName 3.1.0，含提交 `27b8a46` 的最佳调试版），应用已 force-stop、屏幕保持策略已取消；`/data/local/tmp/sdcpp`（约 7.2 GB）和 `/data/local/tmp/ort_neuro*` 测试目录已删除，/data/local/tmp 剩余约 79 GB；未卸载、未清应用数据、未重启。
- 主机清理：已删除本轮下载的 shaderc 压缩包/展开目录、ORT/ONNX Runtime 探针与 AAR、探针源码/日志、重编 sd.cpp 的中间构建目录与 `artifacts\apk-build`。此前原有的 sd.cpp 测试二进制已从手机取回并恢复到：
  - `artifacts\android-build\arm64-v8a-vulkan\bin\sd-cli`（326,051,800 字节）
  - `artifacts\android-build\arm64-v8a-vulkan\bin\matmul-check`（48,528,776 字节）
  这两份是旧 glslc 构建，不是本轮新 shaderc 构建；重编所需源码 `artifacts\sd-src` 仍保留且本地有实验性修改。
- 保留的证据：`artifacts\experiments`（共 52 个目录，包含所有 `dsh_*` 基线与实验 trace/PNG/logcat；新增 `dsh_w_batch_640_p2`、`dsh_x_batch_fhd_p2`、`dsh_y_overlap_640_p2`、`dsh_z_overlap_fhd_p2`、`dsh_aa_e_fhd_p2`）、`artifacts\comparisons`（含本轮 identity/timing 对比图）、`artifacts\at2i.apk`（提交 `27b8a46` 的调试构建）。早期未参与本轮的 `artifacts\tmp` 大文件未动。
- 复测入口：三 prompt FHD 脚本 `artifacts\tmp\final_accept.ps1`（其外部 `phone_job.py` 路径见脚本内）；采样/收集脚本 `collect_latest.py`、`app_query.py`。注意这些脚本可能在设备测试目录清理后仍可复用，但需要用当前最佳 APK 重新建立连接。

## 9. 关键文件与 Git

- 核心源码：`src/apk/node/jni/at2i_fast_dit.cpp`（线程池、NNAPI linear/attention、亲和、10 slot）；`src/apk/node/com/at2i/node/vk/VkPipeline.java`（TE/DiT 步调度、5-of-8 缓存、VAE、trace）。
- 交接依据：本文件；核心代码提交 `4678d69`（亲和）、`35db25a`（10 slot）、`27b8a46`（缓冲复用、UP 切片固定 worker、8 线程纯 CPU 阶段）；全部后续文档提交只改 `report/`。当前分支 `main`，本地工作树干净；无远端操作。

## 10. 2026-12-29 80 分钟运行时保画质迭代

- 约束：只做运行时优化；不改模型、权重、量化、采样、数值路径、prompt，不引入参考图条件。FHD `1088×1920` Prompt #2 是速度基准，三 prompt 同等硬门；画质以 PNG SHA-256 与上一版完全一致为硬门。预算 80 分钟，到点前未开启新长测。
- 提交 `27b8a46` 的改动：
  1. `PassWorkspace`/`AttnSlotState` 移入 `FastDitCtx` 并在 pass 间复用，避免每个缓存步重新分配、清零约 600 MB 缓冲；
  2. FFN `up_gate` 的 4 个 4096 列切片各固定给 1 个图像 NPU worker，文本 worker 顺序跑 4 片；去掉 4 次 slice barrier，图像 worker 的权重拷贝从每层 16 份降到 4 份；
  3. 纯 CPU 阶段（两次 RMSNorm、QK 预处理、V 分块、SiTU）从 6 线程改用 8 线程；行/头彼此独立，结果不变。
- FHD Prompt #2 实测：提交前 `dsh_s_slots10_final_fhd_p2` 440,755 ms → `dsh_aa_e_fhd_p2` **411,594 ms**（−29,161 ms / −6.6%）。5 个实际 pass 为 63,379 / 66,035 / 68,842 / 68,424 / 70,388 ms；基线为 71,168 / 74,303 / 74,018 / 73,783 / 72,615 ms。平均 linear 28,089 → 23,797 ms，elem 3,992 → 3,254 ms，attention 40,993 → 40,259 ms。输出 SHA-256 均为 `c5f67c953961d740bf9cbf13d30b2cb579690cf5c16347e763ff1cbb7059a44d`，逐字节一致。Denoise 平均电池温度 39.9°C（最高 43.4°C），基线 40.3°C（最高 42.3°C）；启动前均先降温。
- 已否决并撤回：`m_img=2048/832` 分块（`dsh_x_batch_fhd_p2` 475,766 ms；linear 快约 6 s/pass，但 attention 由约 36 s/pass 涨到 53 s/pass，逐字节一致但整体慢 35,011 ms）；QK 预处理与 K/V 投影重叠（`dsh_z_overlap_fhd_p2` 449,218 ms；前两 pass 快约 1.6–1.7 s，后三 pass linear 争用/温升反超，整体慢 8,463 ms）。
- 证据：`artifacts/experiments/dsh_aa_e_fhd_p2`、`dsh_x_batch_fhd_p2`、`dsh_z_overlap_fhd_p2`；对比图 `artifacts/comparisons/iter_20261229_fhd_p2_identity.png`、`iter_20261229_fhd_p2_timing.png`；APK `artifacts/at2i.apk`（debug）。
- 验收范围与遗留：本轮只在 FHD Prompt #2 做了完整 8 步对照；Prompt #1/#3 与样张各自画幅（1:1、约 16:9、2:3）尚未复跑，因此不能宣称三 prompt 全部通过。按像素折算，FHD 300 秒目标仍未达成（411,594 ms，差 111,594 ms）。后续最高杠杆是线性阶段把反量化/门控加与 NPU FC 流水化（4 个空闲线程双缓冲）以及把 QKV/UP 的合并作业队列做完整；若仍要求 300 秒且不放宽画质，则继续 blocked。
