# `local-t2i` 交接文档（3.2.0 发布版）

> 状态：**3.2.0 已构建并发布**，tag `v3.2.0` 指向本次交接提交。FHD 300 秒目标仍未达成；当前最佳零画质退化结果为 **FHD Prompt #2 `411,594 ms`**，距目标差 **111,594 ms**。三条测试 prompt 的同等硬门只完成了 Prompt #2 的 FHD 对照，其余两条及样张各自画幅尚未验收。
>
> 收束状态：`main` 与 `v3.2.0` 已推送；工作树干净；约 10 GB 临时/缓存目录已清理；设备已安装 3.2.0 release APK，应用已 force-stop 并熄屏。本轮没有后台任务在运行。
>
> 设备：REDMI K80 Ultra，MT6991，Mali-G925-Immortalis MC12，16 GB 内存，Android 17。应用 `com.at2i.node` 安装为 3.2.0（versionCode 18），模型与数据缓存保留。

## 1. 本次发布

- 版本：`3.2.0`（versionCode `18`，minSdk `28`，targetSdk `35`）。
- 核心代码：`27b8a46`（`perf(fast-dit): reuse pass workspace and pin FFN up slices`）；此前本版代码包括 `b32387e`、`8f2ab58`、`4678d69`、`35db25a` 等 17 个提交。
- 发布说明：`report/release-3.2.0.md`；校验和：`report/SHA256SUMS.txt`。
- APK：`artifacts/release/at2i-3.2.0.apk`，大小 `140,656,887` 字节，非 debug 构建，v2/v3 签名校验通过。
- SHA-256：`0de0a185151773e16600a6c7d5d75c38fae61b7db11ce31e9ddd4f5b2af65a43`。
- GitHub Release：`https://github.com/RePinkert/local-t2i/releases/tag/v3.2.0`，附 `at2i-3.2.0.apk` 与 `SHA256SUMS.txt`。

### 3.2.0 主要内容

- 在原有 Hexagon NPU / Vulkan 路径之上，为 MediaTek NNAPI NPU 加入 W8 Fast DiT（`nnapi_fast_dit`）：后台把 MOSS-Image DiT 与当前 LoRA 合并为 `dit_w8.bin`，模型或 LoRA 变化后自动失效重建。
- 线性层与 attention 走 NNAPI int8；激活按 token 逐行量化，修复整块共享 scale 造成的 FHD 模糊。attention 使用 4 个 NPU worker + 6 个 CPU softmax worker、持久线程池与 10-slot 流水线，并按 CPU 簇做亲和绑定。
- 8 步加速 LoRA 路径启用 5-of-8 缓存（执行步 1、2、3、5、7），输出与上一版 5-of-8 基线逐字节一致；4-of-8、attention 复用等退化方案均未进入本版。
- 每个 pass 复用工作缓冲；FFN up/gate 的四个 4096 列切片固定给对应图像 worker；纯 CPU 阶段使用 8 线程。FHD Prompt #2 从 440,755 ms 降到 411,594 ms。
- 未手动配置 LoRA 且已安装 `moss_accel_default` 时自动启用该加速 LoRA；无加速 LoRA 时默认采样模式为 `full`。`scripts/dev-phone.py` 新增 `--no-lora` 与 `--async-poll`。
- 继续坚持 `CPU_ALLOWED = false`；NPU/Vulkan 失败直接报错，不静默回退 CPU。

## 2. 已实测结果

设备测试配置：MT6991、MOSS-Image（`w4a8_g128`）、`steps=8`、`cfg=1.0`、`seed=42`、`moss_accel_default`、FHD `1088×1920`、Prompt #2；trace 配置为 `engine=nnapi_fast_dit`、`dit_mode_actual=stream`、`keep_dit_resident_requested=true`、`lora_count=1`。

| 场景 | 5-of-8 基线 | 本版 | 变化 | 输出一致性 |
| --- | ---: | ---: | ---: | --- |
| FHD `1088×1920` Prompt #2 | 440,755 ms | **411,594 ms** | −29,161 ms（−6.6%） | 与基线逐字节一致 |
| 640×1280 Prompt #2（既有 10-slot 基线数据，本版未复测） | 203,298 ms | 176,391 ms | −13.2% | 与基线逐字节一致 |

- FHD 五个实际 pass：`63,379 / 66,035 / 68,842 / 68,424 / 70,388 ms`；基线为 `71,168 / 74,303 / 74,018 / 73,783 / 72,615 ms`。
- FHD 分项：TE `24,533 ms`、DiT `353,112 ms`、VAE `32,798 ms`；平均 linear `28,089 → 23,797 ms`，elem `3,992 → 3,254 ms`，attention `40,993 → 40,259 ms`。
- 输出 SHA-256 前后一致：`c5f67c953961d740bf9cbf13d30b2cb579690cf5c16347e763ff1cbb7059a44d`。
- 证据：`artifacts/experiments/dsh_aa_e_fhd_p2`（最佳候选）、`dsh_s_slots10_final_fhd_p2`（对照）、`dsh_x_batch_fhd_p2`、`dsh_z_overlap_fhd_p2`；对比图在 `artifacts/comparisons/iter_20261229_fhd_p2_identity.png` 与 `iter_20261229_fhd_p2_timing.png`。
- 测试与静态检查：`python scripts/check.py` 通过；`python -m pytest -q tests` 为 **291 passed、9 skipped**（需把 Git Bash 加入 PATH；否则可能因找不到 `bash` 报 1 项环境性失败）。
- **测量口径**：上述 FHD 数据来自同源码 debug 构建（提交 `27b8a46`）；非 debug release APK 已安装并核对 `versionName=3.2.0 / versionCode=18`，没有重复 FHD 长测。640×1280 数据来自更早的 10-slot + 亲和基线运行，本版最终提交未复测 640。Prompt #1/#3 与样张比例（1:1、约 16:9、2:3）未复跑，不能宣称三 prompt 全验收。

## 3. 当前实现要点

- `src/apk/node/jni/at2i_fast_dit.cpp`：NNAPI Fast DiT 主体。`FcDynOp` 封装 int8 FC，`AttnWorker` 封装 QKT/PV；attention 使用 4 个 NPU worker + 6 个 CPU softmax worker、10 个 slot；`detect_attention_affinity_masks` 按 `cpuinfo_max_freq` 分低频/高频簇；`PassWorkspace` 跨 pass 复用；FFN up/gate 四切片固定 worker；纯 CPU 阶段 8 线程。
- `src/apk/node/jni/at2i_fast_dit_jni.cpp` / `at2i_fast_dit.hpp`：JNI 入口 `nativeOpen/Close/RunPass`。
- `src/apk/node/com/at2i/node/vk/VkPipeline.java`：引擎选择、5-of-8 缓存步、TE/DiT/VAE 调度与 trace。`useFastDit` 需 `NativeFastDit.isAvailable()` 且存在原始 DiT 权重；`reuseStep` 需 `useFastDit && useLoRAOverlay && !stepCfg && numSteps == 8` 且存在 `prevPred`，复用的是步 4、6、8。
- `src/apk/node/jni/at2i_compiler_core.cpp` 等：W8 缓存构建/LoRA 合并；`CompiledStore.ensureDitW8Cache` 负责缓存签名与重建；相关内核模板在 `src/apk/node/assets/templates/`。
- `src/apk/node/com/at2i/node/vk/MossScheduler.java`：采样时间步与 sigma；当前验收为 8 步、`cfg=1.0`。

## 4. 约束、质量门与否决方向

原始约束：

- FHD `1088×1920` 三条测试 prompt 均 ≤300 秒；MOSS-Image、`steps=8`、`cfg=1.0`、`seed=42`、`moss_accel_default`。
- 美学以三张参考样张（雪地黑狼与红斗篷女子、故障黑发少女、瑞士山景双曝光）为准；5-of-8 是可接受的质量下限；4-of-8 已否决。
- 用户不提供 Linux x86_64 主机；允许 LiteRT NeuroPilot 与设备端 ORT NeuroPilot EP 子图验证；最终路径必须进 APK。
- 运行时迭代只动运行时：不改模型、权重、量化、采样、数值路径、prompt，不把参考图作为生成输入。
- 设备红线：不 root、不解锁、不刷机、不重启、不卸载、不清数据、不改系统设置、不 CPU 回退、不超分。

已否决并撤回的方向：

| 方向 | 观测 | 结论 |
| --- | --- | --- |
| 4-of-8 缓存 | FHD 364,351 ms；MAE 15.095、PSNR 20.587 dB | 用户否决 |
| 4-of-8 替代顺序 | 640 155,625 ms；MAE 9.336 | 画质不达标 |
| K/V 2× 池化 | 640 150,347 ms；面部糊化 | 否决 |
| 末段 16 层 attention 残差复用 | 640 157,979 ms；整体糊化 | 触发退化停止线 |
| 10 slot 换成 6 NPU + 4 CPU | 640 190,339 ms | 无并发收益 |
| 6 个 softmax 全固定低频 / 5 低频 + 1 高频 | FHD 526,273 ms / 640 183,064 ms | 更慢 |
| 查询块/键块放大到 4160 | FHD 466,720 ms；双侧 640 输出 MAE 39.20 | 更慢或数值改变 |
| 线性 `m_img` 放大到 2048/832 | FHD 475,766 ms；linear 快约 6 s/pass，但 attention 约 36→53 s/pass | 像素一致但整体慢，撤回 |
| QK 预处理与 K/V 投影重叠 | FHD 449,218 ms；后三 pass 线程争用/温升反超 | 像素一致但整体慢，撤回 |
| 6 NPU attention worker | 4×2.68 ≈ 6×3.99 ms，单次延迟 +49% | 吞吐不增 |

## 5. 阻塞、后端结论与下一步

当前最佳零退化 = **411,594 ms**，仍差 **111,594 ms**；已验证的零退化优化不足以达到 300 秒。当前约束下目标继续标记 **blocked**。

- NNAPI 自研 Fast DiT 的 linear 已约 70–80 TOPS 有效吞吐；attention 约 310–314 tile/s，4 个 NPU worker 接近饱和；只靠加线程或调用更碎不会带来质变。
- ORT NeuroPilot EP 的设备端探针已跑通 NPU-only 子图：FP16 `[1024,3072]×[3072,3072]` 约 19.72 ms；融合 QK→Softmax→PV 单会话 5.68 ms；多会话 2 路后吞吐饱和，整体约 310–321 run/s，与自研 NNAPI 同级，且线性层更慢，不能作为 300 秒现成解。量化图在该 EP 上不被认领。
- Vulkan/GPU 不是整图替代路线：关闭 coopmat 后 Q4_K 大矩阵约 297 GFLOPS，但 FHD F16 attention 与整图仍不现实；ExecuTorch Vulkan 在 640×1280 数分钟只到第 3 个去噪步。
- LiteRT NeuroPilot / NeuronAdapter / ExecuTorch MediaTek 需要 Linux 主机或预编译 MT6991 产物，当前 Windows-only 环境无法推进。已有公开风险：AOT 缺少 MDLA flags、per-channel 量化被拒等。
- 下一步优先级：
  1. 线性阶段把 CPU 量化/反量化/门控加与 NPU FC 流水化（双缓冲；4 个空闲线程），并合并 QKV/UP 作业队列；估计仍可省数秒/pass，但不足以独立填平 111.6 s。
  2. 先补细粒度计时与温度/各核频率可观测性，避免在热态波动上误判。
  3. 若仍坚持 300 秒且不放宽画质，需要提供 Linux x86_64 环境/预编译 NPU 产物，或放宽画质、步数、LoRA 或时间指标中的至少一项。
- 继续条件与旧版一致：Linux/LiteRT/Neuron SDK 路线优先做单 DiT block 的 FP16-safe 导出与 AOT/JIT 审计，再谈整图接入；不要把 ORT EP 的“可运行”误认为性能收益。

## 6. 复现入口

- 构建 APK（非 debug）：`powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-apk.ps1`，输出 `artifacts\at2i.apk`；debug 构建追加 `-Debug`。
- 安装：`powershell -File scripts\install-apk.ps1 -Apk artifacts\release\at2i-3.2.0.apk`（或直接 `adb install -r -g`）。
- 校验：`python scripts\check.py`；`python -m pytest -q tests`（PATH 加 Git Bash）。
- 真机复测：`scripts\dev-phone.py` 现支持 `--async-poll`、`--no-lora`；FHD 运行约 7–8 分钟，测试前建议先 `force-stop` 并熄屏降温到约 37–38°C。`scripts\dev-phone.py` 的 USB 路径依赖 debug 构建的 `run-as`；非 debug release APK 的同等长测需走局域网/前台 UI 或另接 token。

## 7. 设备、清理与保留物

- ADB：`tools\platform-tools\adb.exe`；序列号 `HYWGSOFQDU9HBY8T`；调用前设置 `ADB_VENDOR_KEYS=%USERPROFILE%\.android\adbkey;<repo>\artifacts\adbhome\.android\adbkey.project`，所有调用带超时。
- 设备当前：已安装 `com.at2i.node` 3.2.0 release（versionCode 18）；应用 force-stop、屏幕保持取消并熄屏；`/data/local/tmp/sdcpp` 与 `/data/local/tmp/ort_neuro*` 等旧测试目录已删除，未卸载、未清应用数据、未重启。
- 本次已清理：`artifacts/tmp`（约 9.4 GB，含旧模型临时文件、候选 APK、测试脚本）、`artifacts/apk-build`（约 311 MB）、`artifacts/test-tmp`（约 179 MB）、`artifacts/java-check`（约 58 MB）、`artifacts/at2i.apk.idsig`、根目录 `.pytest_cache`、`artifacts/.pytest_cache`、`torchinductor_28174`、脚本/测试/源码下的 `__pycache__`；合计释放约 10 GB。
- 保留：`artifacts/release/at2i-3.2.0.apk` 与 `at2i-3.1.0.apk`、`artifacts/at2i.apk`（最新非 debug 构建）、`artifacts/experiments`（128 MB 证据）、`artifacts/comparisons`、`artifacts/sd-src`、`artifacts/android-build`、`artifacts/hexagon`、`artifacts/aar`、`tools/`、`models/`。`artifacts/tmp` 中的旧复测脚本（如 `final_accept.ps1`）已随清理删除，不可再直接引用。
- 旧 release 资产与说明保留：`artifacts/release/at2i-3.1.0.apk`、`report/release-3.1.0.md`；历史实验记录在 `report/spike.md`、`report/arm-t2i-research.md`、`report/spike-gpu-era.md`。

## 8. Git 与发布状态

- 分支 `main`；`v3.2.0` 为本次交接提交；`main` 与 tag 已推送到 `origin`（`https://github.com/RePinkert/local-t2i`）。
- 工作树干净；没有未提交的源码、文档或发布资产变更。
- 版本切换点：`v3.1.0` → `v3.2.0`；本版未改变原有 Hexagon/Vulkan 架构接口，新增 NNAPI Fast DiT 路径与 W8 缓存链。
