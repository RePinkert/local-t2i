# `local-t2i` 冷启动交接文档（2026-12-28，人工中断）

> 状态：**目标未完成，用户已要求中断本轮自主迭代**。持久化目标 `goal-00579fb2-b438-4b65-8f6d-2ba96bf5d040` 已暂停（paused）。
> 当前工作树与手机安装的 APK 都是**实验中的中间状态**，不是已知可验收版本。不要直接 commit / tag / 发布。
> 本文档位于项目工作区 `report/handover.md`（`report/` 下的 Markdown 是静态检查豁免的交付物目录），取代旧的 2026-12-04 小米平板时代 handover（旧内容见 git 历史）。证据、trace、截图与临时脚本仍在 `BRAIN\scratch\goal_fhd_fast\round1`，不进版本库。

用于简写的路径：

- `ROOT = C:\Yet\Playground\local-t2i`
- `BRAIN = C:\Users\28174\.gemini\antigravity\brain\3bd80916-2904-4b6a-be75-3398ba56fdb9`
- `ROUND1 = BRAIN\scratch\goal_fhd_fast\round1`（本轮所有实测图、trace、logcat、临时脚本）
- 旧参考目录：`BRAIN\scratch\goal_fhd_fast\pc_npu_e2e_sim\`、`BRAIN\scratch\goal_fhd_fast\pc_teacache_sim\`、`BRAIN\scratch\extra_prompts_bench\`

---

## 1. 目标与用户约束（必须保留）

- **核心目标**：真机（天玑 9400 / MT6991，REDMI K80 Ultra `25060RK16C`，序列号 `HYWGSOFQDU9HBY8T`，15 GB RAM）上，对 [prompt.txt](file:///C:/Users/28174/Downloads/prompt.txt) 的 3 条 prompt 都能**直出 `1088×1920` FHD**。
- **主验收配置**：`steps=8`、`cfg=1.0`、`seed=42`、默认开启加速 LoRA（`moss_accel_default`），端到端 **≤300 s**（计时口径沿用 `trace.json` 的 `total_ms`：tokenize + TE + DiT + VAE；App 进程已启动且 `dit_w8` 编译缓存就绪，不含安装/首次编译；更快不限），同配置可重复复现。
- **用户明确回答的边界**：
  1. 不同 prompt 都要能复现（指 prompt.txt 的 3 条 prompt；不是只测 Hero）。
  2. 质量以**手机端出图自检**为准；不要求手机对 PC 的 MAE/PSNR 35 dB 硬门槛，但必须目检美学对齐、质量不下降（无重影、糊化、过曝、纹理崩坏等）。
  3. 美学/质量/稳定是硬约束，不可为速度牺牲；连续 2 轮无实质进展或遇到不可逆/超范围选择，停在工作树可用状态并带证据汇报。
  4. **工具链不限**；用户特别提示 Vulkan 的内存分配/Memory Aliasing 理论上限高，可评估 Vulkan，但不要求必须用 Vulkan。
  5. **对改动不设限**（可以改数值/缓存/架构），只要画质不下降且满足红线。
  6. 3 条 prompt **全部 FHD**；如果是 8 步，应当使用加速 LoRA；**必须解决**：
     - 加速 LoRA 在手机端添加后**主动自编译**；
     - 当前后端下的**图片画质损毁**问题。
  7. 设备/操作授权与收尾默认：允许重建覆盖安装 APK、force-stop、adb forward、拉日志/trace/图片、读写 App 私有目录和 `/data/local/tmp/goal_bench`、必要时重生成手机 `dit_w8.bin`；禁止 root/解锁/刷机/系统服务/开机自启、卸载 App/清用户数据、重启手机；仅可临时 `svc power stayon` 并还原。
  8. 未覆盖的新歧义：可逆且不碰红线的选最保守方案并记录；不可逆/超范围/改验收配置的先停下汇报。
  9. 继续迭代直至 FHD 五分钟内推理且美学/质量不下降；尽量消除“后端处理器占用拉不满”的瓶颈以最大化速度。
  10. 收尾默认：**不 commit / 不 tag / 不 push**；清理 `/data/local/tmp/goal_bench`、还原 `svc power stayon false`、关闭持久 adb 守护、**保留手机编译缓存**；实验产物放 BRAIN 的 scratch；结果与下一步写回本 handover。
- **不可违背红线**：
  - 不 root、不解锁 bootloader、不刷机、不装系统服务、不做开机自启；源码禁止 `su`、`adb root`、`magisk`、`fastboot flash`、`BOOT_COMPLETED`、`pm enable`、`termux-boot`。
  - 任何生成不得落在 CPU（`CPU_ALLOWED=false`；GPU/NPU 失败不得回退 CPU）。
  - **禁止超分**；只做加速 LoRA；保留 `4/8/12/16/25` 步预设，不新增“极速 8 步 / 标准 25 步”预设按钮；不新增温控降速保护。
  - 代码零注释（`check.py` 强检）；`src/apk/node/com/at2i/node/vk/*.java` 禁止 Java Lambda；Windows PowerShell 5.1 用 `;`。
  - 仓库仅 `README.md` + `AGENTS.md`；临时/实验产物放 scratch / `artifacts/`；设备脚本自己探测目录，二进制经 `adb push` 到 `/data/local/tmp`。
  - 验收证据只认进程表、端口、HTTP 响应、`trace.json`、像素统计与手机端输出图目检；截图不算证据。

---

## 2. ADB / 真机环境与坑

- ADB：`ROOT\tools\platform-tools\adb.exe`
- 双密钥环境变量（真机授权的是 `adbkey.project`，**每次 adb 或 `dev-phone.py` 前都要设**）：
  ```powershell
  $env:ADB_VENDOR_KEYS = "C:\Users\28174\.android\adbkey;c:\Yet\Playground\local-t2i\artifacts\adbhome\.android\adbkey.project"
  ```
- 持久 adb 守护：先用 `robot` 启动 `adb nodaemon server`（DSH 用 `run_in_background`；Gemini 旧工具用 `IsDaemon: true`）。**结束清理前不要杀它**，否则活跃 forward 会让 HyperOS adbd 卡 `offline`。
- 长测前：`adb -s HYWGSOFQDU9HBY8T shell "svc power stayon usb; input keyevent KEYCODE_WAKEUP"`。**息屏/退后台会把墙钟拉长到十几分钟**，不是算法慢（旧 logcat 里 `1128384 ms` 等就是息屏冻结，不要误判成 NPU 编译/死锁）。
- 收尾已做（2026-12-28）：`svc power stayon false`（`stay_on_while_plugged_in=0`）；删除 `/data/local/tmp/goal_bench`；`adb forward --remove-all`；`adb kill-server`；无 adb 进程。下一线程需重新启动守护。
- 安装新 APK 后，App 刚重启可能还读到旧 `dev_session.json`，立刻 POST 会 `RemoteDisconnected`；确认进程/服务就绪（约等 4–6 秒）再发请求，或重试。
- 构建/安装命令：
  ```powershell
  Set-Location C:\Yet\Playground\local-t2i
  powershell -ExecutionPolicy Bypass -File scripts\build-apk.ps1 -Debug
  # 必须 -Debug：manifest 默认无 debuggable；run-as / dev_session 需要 Debug
  adb -s HYWGSOFQDU9HBY8T install -r -g artifacts\at2i.apk
  ```
- 静态检查与单测：`powershell -ExecutionPolicy Bypass -File scripts\check-all.ps1`（本轮改完代码后**尚未跑过**；旧 handover 时是 `291 passed, 9 skipped`）。
- 测试辅助（均在 ROUND1，不在仓库）：
  - `phone_job.py`：调用 `ROOT\scripts\dev-phone.py` 的 HTTP/adb 逻辑，支持 `--width/--height/--tier/--prompt-file/--steps/--accel/--cfg/--seed/--no-lora/--out`，异步提交并轮询 `/health`，保存 `output.png`、`trace.json`、`logcat.txt`、`request.json`、`response.json`。`--prompt-file` 不带 `--prompt-line` 时读整文件（保留换行）。
  - `pc_ref_p2_fhd.py`：PC 端 Prompt #2 FHD W8 模拟脚本（**产出为纯噪声，暂不可信**，见 §5）。
  - `bench_fc_shapes.cpp` / `bench_fc_shapes`：手机 NPU FC 形状/并发/精度微基准。
  - `pc_ablation_prompt.txt`：从旧 `pc_ablation.py` 抽取的白西装少女 prompt（226 tokens，含换行）。

---

## 3. 仓库 / 设备当前状态（重要）

- 仓库 `main`，HEAD `27a1282 chore(release): merge v3.1.0 into main`，**未提交 dirty**（旧 handover 的 53 个修改文件 + 本轮修改）。本轮净增改动在 `NodeServer.java`、`CompiledStore.java`、`VkPipeline.java`、`at2i_fast_dit.cpp`（后两者属已 dirty 文件）。
- **手机当前安装的 APK = 本轮最后一次构建（含未收敛实验）**，不是已知可验收版本。当前源码/安装版关键特征：
  - `useFastDit` 已恢复为 `NativeFastDit.isAvailable() && store.rawDitFile(ckptId) != null`（当前走 fast NNAPI；曾临时置 false 做 Vulkan 对照，已还原）。
  - `reuseStep` 已恢复 `numSteps == 8`（5of8 缓存生效）。
  - `at2i_fast_dit.cpp`：`kThreads=8`（attention）、`kLinThreads=4`（linear）；online per-tile softmax；**QKT 输出 scale = 64/127、PV 输出 scale = 64/127（pv_out_mul=64）**；带采样诊断日志 `attn_qkt_range` / `attn_pv_range`。
  - `VkPipeline.java`：`VAE_WORKERS=2` 并行 VAE；带细粒度计时字段。
  - `NodeServer.java` / `CompiledStore.java`：已加入 LoRA 主动自编译逻辑（编译通过、启动时缓存 current 未触发重编译，**尚未做 toggle 实测**）。
  - **尚未实现**“归一化 P + PV ±2”修复（见 §6）。
  - 当前安装版最后一次跑的是 `640×1280`、Prompt #2、4 步、seed42（`ROUND1\qkt64_pv64_640_p2_s4`）：仍糊图，`pixel_healthy=true`，说明健康判定不识别糊化。
- **已保留的手机数据**：
  - App：`com.at2i.node`（3.1.0/17），Debug 可 `run-as`。
  - W8 缓存：`files/at2i/vk/compiled/dit/moody-moss-mix-v4-1/dit_w8.bin`（4,762,882,048 bytes，22:01 生成，含默认 `moss_accel_default` 全秩合并；sig 当前匹配）与 `dit_w8.sig`。
  - LoRA 真实路径：`files/at2i/models/loras/moss_accel_default.safetensors`（74,404,704 bytes，是 MOSS20Turbo 的 rank-16 SVD 导出；注意顶层 `files/at2i/loras` 是空目录，真实目录在 `models/loras`）。
  - 其他缓存：`files/at2i/vk/compiled/` 下 `w4a8_g128`（Vulkan tier 块）、`w4a8_g128_lora`（LoRA bypass/merge 块）、`vae/flux2_vae_t256_fp16.pte`（55,972,486 bytes）、`vae_bn.bin`、`qwen35` TE 模板；raw DiT 在 `files/at2i/vk/raw/`；输出与 trace 在 `files/at2i/out`、`files/at2i/traces`（保留）。
  - `/data/local/tmp/goal_bench` 已清理；`/data/local/tmp` 仅剩旧的 `dalvik-cache`。
- 本地 `artifacts\at2i.apk` 为最后一次构建（134.1 MB）；`artifacts\apk-build\so\libat2i_fast_dit.so` 对应此版本。无本地已知良品旧 APK 存档，需要时重建/回退源码常量。

---

## 4. 本轮在源码中做的改动（git 未提交）

### 4.1 `src/apk/node/jni/at2i_fast_dit.cpp`（untracked 新文件，旧 handover 已存在；本轮继续改）

1. **细粒度计时**：pass 的 `summary_json` 增加 `lin_qkv_ms/lin_o_ms/lin_up_ms/lin_down_ms`、`attn_prep_qk_ms/attn_prep_v_ms/attn_core_ms`、`attn_qkt_ms/attn_copy_ms/attn_softmax_ms/attn_pv_ms/attn_acc_ms`；`attn_*` 的 qkt/copy/softmax/pv/acc 是 4/8 个 worker 线程的**累计和**（可超过墙钟）。`FcDynOp::run()` 与 attention QKT/PV 增加 `execCompute` 返回码错误日志（目前只记日志，不中止）。
2. **Attention 改 online per-tile softmax**：
   - `AttnWorker` 从每 worker `s_shm[3]/p_shm[3]` + 3 个 exec 改为单个 `s_shm/p_shm/qkt_exec/pv_exec`（`init(dev,mq,kt)` 去掉了 tiles 参数）；`ensure_pools` 同步调用。
   - 新增 `softmax_tile_to_u8()`：每 tile 内局部 max → exp/sum → **目前仍按 `P_u8=round(255*e)`（未归一化）量化**。
   - worker 内按 tile 做 `QKT → softmax → PV`；维护每行 `rmax/rsum/o_acc`，用 `alpha=exp(oldmax-newmax)`、`beta=exp(localmax-newmax)` 在线合并；最终 `o_acc/rsum` 写回 `attn_fp16`。
   - 旧函数 `softmax_to_u8_tiles()` 已不再调用但仍留在文件中；后续可删。
   - 当前 **QKT 输出 scale 64/127**、`score_mul=64*127/sqrt(HD)`；**PV 输出 scale 64/127**、`pv_out_mul=64.0f`。这两项是本轮末端精度实验状态，下一线程可直接改。
   - 采样诊断：在 `(li % 8)==0 && j==0 && kti==0` 时扫描首 tile 的 QKT 输出（`attn_qkt_range li=... s_absmax=... s_sat=... logit_absmax=...`）与 PV 输出（`attn_pv_range li=... pv_absmax=... pv_real_max=... pv_sat=...`），打印到 logcat tag `at2i_fast_dit`。`pv_real_max` 是按当前 `pv_out_mul/127` 换算的 FC 实值量级。
3. **线程模型**：`kThreads=8`（attention worker 数、`attn_w` 数组、在线计时数组），`kLinThreads=4`（linear 的 fc 数组/线程数）。T=8 实测**没有**带来 attention 墙钟改善；需重新评估是否回退 4。
4. 旧改动仍在（输入自旧 handover）：W8 线性、FFN up/gate、down K-split、V m_img/kernel、Q/K/V 等。

### 4.2 `src/apk/node/com/at2i/node/vk/VkPipeline.java`

- **并行 VAE**：新增 `VAE_WORKERS=2`；load 两个 `flux2_vae` ExecuTorch Module；按 tile 批次并行 forward（每 worker 一个 Module，持 `tileResults`），主线程按原 tile 顺序做 `buildFeatherWeights` + `accumulateTile` 保持叠加顺序与进度上报；异常收集并 rethrow；finally 逐个 `safeDestroy`。已在 640 测试中编译/运行未崩（`ROUND1\t8_qkt64_640_p2_s4` VAE 12.78 s；`ROUND1\qkt64_pv64_640_p2_s4` 12.56 s），**FHD 未验证**，是否真加速不确定（此前 640 VAE 约 10.7–12.5 s，无显著变快）。
- 其它本轮曾临时改又已还原：`useFastDit=false` 已恢复；`reuseStep` 已恢复 `numSteps == 8`。
- 当前仍保留细粒度 trace 字段（通过 fast_dit 的 `cond_chunks` 透传）。

### 4.3 `src/apk/node/com/at2i/node/vk/CompiledStore.java`

- 抽出 `ditW8Signature(ckptId, raw, loras)`（保持原签名字符串格式完全一致）；新增 `public boolean isDitW8CacheCurrent(String ckptId, List<LoraItem> loras)`：要求 raw 存在、`dit_w8.bin` 存在且 >1 GiB、sig 文件内容等于当前签名。
- `ensureDitW8Cache` 改用它。旧签名/旧缓存兼容（当前手机 22:01 的 has-iLoRA 缓存仍匹配）。

### 4.4 `src/apk/node/com/at2i/node/NodeServer.java`

- 新增 import `NativeFastDit`；新增 `w8WorkerRunning`（AtomicBoolean）、`w8CacheDirty`（volatile boolean）。
- 新增 `activeLoraItemsForCache()`（与 `generateVulkan` 同样构造 `CompiledStore.LoraItem`：`store.activeLoras()` 顺序 + 文件存在 + strength）。
- 新增 `scheduleW8CompileIfNeeded()`（daemon worker，`w8CacheDirty` 循环重试）：
  - 启动后 `start()` 末尾触发；LoRA `toggleLora`、`updateLoraStrength`、`deleteLora`、模型导入/删除、`updateSettings` 末尾都触发。
  - 仅当 `NativeFastDit.isAvailable()`、active checkpoint 非空、`rawDitFile` 存在、且 `isDitW8CacheCurrent` 为 false 时才真正编译。
  - 编译前 `vkJobActive.compareAndSet(false,true)` 与生成/其它编译串行；忙碌时 dirty=true 并 sleep 500 ms 重试；完成后释放；持 `at2i:w8lora` WakeLock 40 min；进度写 `vkMode/vkPhase/vkPercent/vkDetail/vkEtaSec`；取消/异常清 dirty 并停止重试。
  - `/health` 的 `downloading=NodeService.downloading || vkJobActive.get()` 会变 true；但 `running` 只看 `running || vkGenerating.get()`，主动编译时 `vkGenerating` 仍 false，所以 `running` 可能是 false。下一线程可决定是否让 UI/健康语义更一致。
  - **未实测**：每次设置变更启动一个 worker 的路径、与生成并发/取消路径、编译失败后的行为。

### 4.5 未修改但相关

- `scripts/dev-phone.py` 仍为旧工作树版本；未改。
- `README.md`、`AGENTS.md` 未改；仓库没有新增文件（本轮产物全在 BRAIN scratch）。
- 本轮改完代码后**没有**跑 `scripts/check-all.ps1`；只跑了多次 `build-apk.ps1 -Debug`（均构建成功）。

---

## 5. 本轮实测结果与关键证据

### 5.1 FHD 不是死锁/OOM，是真慢 + 画质坏

- 起点：设备上实际安装的是 22:37 旧 APK，而工作树/本地 APK 是 23:35 构建；先安装 23:35 后做基线。
- **FHD 基线（Prompt #2，1088×1920，8步，cfg=1.0，seed=42，LoRA ON，当前 23:35 APK）**：`ROUND1\phone_fhd_p2_2235apk\`
  - `total_ms=536,044`：`te_ms=22,847`，`dit_ms=476,117`，`vae_ms=30,353`，`tokenize+...` 其余约 6.7 s。
  - 5 个计算 pass：`86.5, 87.6, 95.4, 96.0, 95.2 s`（step 4/6/8 复用仅 1–2 ms）；每 pass `linear≈24–27 s`、`attn≈58–64 s`、`elem≈4.2–4.6 s`。
  - `vm_hwm_kb=8,099,112`（8.10 GB），`min_mem_avail_kb=5,137,428`（5.14 GB），`pixel_healthy=true`，`nan=0`，`clip_pct=0.000`。**无 OOM**。
  - 输出图肉眼：严重糊化/文字状 glitch，脸丢失；输出 SHA-256 与 23:07 旧图 `fhd_prev_2307.png` 完全一致（`8a472382…`）。旧 logcat 中 22:39–23:07 的 FHD 也是真实跑完，非卡死；1100 s 首 pass 是息屏冻结导致。
- 旧 handover “FHD 首跑 /health 超时 / 内存怀疑”已解释：不是死锁/OOM，是总时间超长 + 客户端超时；`/health` 30 s 限制与屏幕冻结问题。
- 384 基线：384×672 猫 8步（旧）输出清晰且字节确定；384×672 Prompt #2 8步在线 softmax 版 90.9 s 清晰（`ROUND1\online_384_p2_s8`，5 步 pass 8.5–11.9 s）；384×672 白西装 prompt 清晰（`ROUND1\online_384_pcablation_s8`）。旧 FHD 上 `pixel_healthy`/`clip_pct` 为真/0 并不能发现糊化。

### 5.2 质量问题的定位实验（已收敛到 fast DiT / attention）

| 实验 | 配置/路径 | 结果 |
|---|---|---|
| 384×672 Prompt #2 4步（旧 fast，QKT32/PV16） | `ROUND1\probe_384x672_s4` | 清晰和风少女 |
| 384×672 Prompt #2 8步（online softmax） | `ROUND1\online_384_p2_s8` | 清晰、总 90.9 s |
| 576×1152 Prompt #2 4步（单 K tile） | `ROUND1\probe_576x1152_s4` | 可辨认的画风图 |
| 640×1280 猫 8步（fast，旧版） | `ROUND1\probe_640x1280_cat_s8` | 清晰猫 |
| 640×1280 **100-token 长猫** 8步（online） | `ROUND1\longcat_640x1280_s8` | 清晰猫；`pos_tokens=100`，排除“长文本/multi-tile 必坏” |
| 640×1280 Prompt #2 4步（fast 旧 QKT32/PV16） | `ROUND1\probe_640x1280_s4` | 糊 |
| 640×1280 Prompt #2 8步（fast，online QKT32/PV16） | `ROUND1\online_640x1280_p2_s8` | 糊 |
| 640×1280 Prompt #2 8步 **关 5of8 缓存**（fast） | `ROUND1\nocache_640x1280_p2_s8` | 仍糊；缓存不是根因 |
| 832×1248 Prompt #2 8步（fast，online QKT32/PV16） | `ROUND1\online_832x1248_p2_s8` | 明显糊/脸空白 |
| 576×1152 白西装 prompt 8步（fast，单 K tile） | `ROUND1\pcabl_576x1152_s8` | 清晰可辨（虽风格glitch） |
| **Vulkan DiT 640×1280 Prompt #2 4步** | `ROUND1\vulkan_640x1280_p2_s4` | **清晰锐利**和风少女，与 PC 参考一致；total 663.2 s（TE24.8+DiT617.3+VAE13.6），太慢 |
| FHD 1088×1920 白西装 prompt 8步（fast） | `ROUND1\online_fhd_pcablation` | 严重模糊；total 542.8 s（TE24.7+DiT478.4+VAE32.1），5 pass 87.5–94.9 s；PC `moss_accel_default_roundtrip.png` 清晰 |
| FHD 1088×1920 Prompt #2 8步（fast，多种改动） | `ROUND1\online_...`、`qkt64...` | 糊/文字状 glitch |

**结论**：Vulkan DiT（同一 prompt/seed/res/LoRA/VAE/TE）能出清晰图，而 fast NNAPI 出糊图；因此退化来自 fast DiT 的数值路径，不是 TE/VAE/LoRA/模型本身，也不是单纯 4 步/5-of-8 缓存。Vulkan 虽质量好但 640 4 步 DiT 就 617 s，FHD 不可接受。

**可能的差异**（旧 handover 的“384 清晰”是 QKT32/PV16、T=4、旧全局 softmax 时）：
- fast 用的是 int8 attention，QKT/PV 输出 scale 固定；Vulkan 是 ExecuTorch W4A8 全精度 attention。长序列时 fast 的 PV 固定输出范围饱和最明显。
- 另注意：手机 TE 使用 Q4 量化与 Vulkan chunk，PC W8 模拟未必等价；不要把 PC W8 p2 模拟噪声当判据。

### 5.3 采样诊断（关键，决定下一步修法）

配置：640×1280、Prompt #2、4步、seed42、fast；命令日志在 `ROUND1\t8_qkt64_640_p2_s4\logcat.txt`（QKT64/PV16）与 `ROUND1\qkt64_pv64_640_p2_s4\logcat.txt`（QKT64/PV64）。`j==0` 为 head 0/首 Q 分块/首 K tile 采样，layer 0、8、16、24、32、40。

- **QKT ±64**：所有采样层 `s_sat=0`；`logit_absmax≈7.8, 12–21, 13–16, 18–19, 28.9–30.3, 27–35`。说明 ±64 足够；QKT ±32 在 layer40 等可能轻微裁切，但不是糊图唯一/主要原因（先试过 QKT64 仍糊）。
- **PV ±16（QKT64）**：`pv_absmax` 多次 127/128，`pv_sat` 很大：例如 step1 layer0 `pv_sat=2329`（out of q_valid×128≈213k），step2 layer0 `pv_sat=48410`（约 23%）；layer8/16/40 也有大量饱和。
- **PV ±64（QKT64）**：多数层不饱和（pv_real_max 约 11.6–57.4），但 layer0/40 仍 `pv_sat=3722/1436`，`pv_real_max=64.5`；仍糊。
- **PV ±4（QKT±8）**：图像完全崩成彩色噪声（`ROUND1\prec_640x1280_p2_s8`），是严重饱和的典型表现；教训：不能靠缩小范围，未归一化的 PV 输出随 token 数增长会溢出。
- **QKT ±8 + PV ±4** 同时收紧不可取；当前 QKT64/PV64 仍糊，证明还需要正确处理 PV 动态范围/归一化。

### 5.4 时间拆解与 NPU 并发微基准

- FHD 1-step 猫（`ROUND1\profile_fhd_cat_1step`）：`pass_ms=88,958.5`；`linear_ms=26,566`（`qkv 6,451 / o 2,358 / up 11,787 / down 5,970`）；`attn_ms=58,133`（`prep_qk 2,163 / prep_v 515 / core 55,456`）；`elem_ms=4,162`。core 内累计（4 threads）`qkt 50,374`、`pv 56,664`、`softmax 108,235`、`copy 793`、`acc 2,101` ms → 每线程约 54 s 工作量，线程在 NPU 等待与 CPU softmax 之间交替，**NPU 与 CPU 锁步、都未满负荷**。
- 384×672 8 步 hot pass 约 8.5–9.4 s；640×1280 8 步（T4、online）`pass ≈ 29.3–30.8 s`（linear ~15.6–17.2，attn ~10.9–11.8，softmax 累计 ~16.4–16.8，见 `ROUND1\prec_640x1280_p2_s8` 的 trace 与 timing；QKT64/PV64 那次 T8 `attn_core` 约 10.5 s，T4 online 约 10.7–11.7 s，T8 没改善）。
- FHD 在线版（QKT32/PV16，T4，白西装 prompt `online_fhd_pcablation`）pass 87.5–94.9 s，softmax 累计 ~106–112 s（与旧全局 softmax 108 s 基本一样）；linear 25–28 s。
- NPU 形状/并发微基准（`ROUND1\bench_fc_shapes.cpp`，输出在聊天；设备已清基准但源码在）：
  - `QKT i8 2048×2880×128` 288 calls：T4 best 330.6–338.3 ms；T1 2052 ms；T2 531 ms；T3 452 ms；T8 350 ms（**4 路并发就基本饱和，T8 无额外收益**）。
  - `QKT 2112×2752×128` T4 333.6–343.8 ms；`N=3072` T4 366–373 ms（更慢）；`N=2560` 302.5 ms；`K=256`（把 K padding 加倍）664.8–725.6 ms（基本翻倍）；`QKT transpose 2880×2048×128` 342.5 ms（无收益）。
  - `PV u8 2048×128×2880` 288 calls：T4 best 352.9–368.6 ms；T1 2230 ms；T2 787 ms；T8 371 ms；`PVT 128×2048×2880` 357–368 ms（转置无收益）；`PV 2112×128×2752` 349.8–360 ms；`PVT` 无收益；`PV 2048×256×2880` 480.7 ms（更慢）。
  - **FP16 / FP32 FullyConnected 均 UNSUPPORTED**（`QKT fp16`, `PV fp16`, `QKT fp32`）；当前只能 int8/uint8 FC。
  - 结论：形状优化/PV 转置/FP16 都无捷径；attention 的 NPU 时间下限约 28.7 s/pass（QKT 13.9 + PV 14.8，按 288 calls 基准折算 ×42 层）。**加上 linear ~25 s、elem ~4.5 s、TE ~23 s、VAE ~30 s，要在 5 个计算 pass 下端到端 ≤300 s，仅靠现有 dense 算法不够**；必须减少计算量（如从 5 个 pass 降到 4 个并无质量损失，及/或更聪明地重叠 CPU/NPU、减少 attention 计算），或改用更快的算子/算法。注意“5 分钟”目标下，Vulkan DiT 已实测远慢（640 4步 663s），不可作主路径。

### 5.5 PC 参考 / 其他产物

- `BRAIN\scratch\goal_fhd_fast\pc_npu_e2e_sim\npu_full_p8_5of8.png`：`pc_ablation` 白西装 prompt、FHD、8步、5of8、W8_pc + int8 attention、MOSS20 全 LoRA 的 PC 参考，**清晰**。
- `BRAIN\scratch\moss_accel_default_roundtrip.png`：同一 prompt、FHD、8步、rank16 SVD 导出 LoRA 的 PC 参考，**清晰**（证明 `moss_accel_default` 本身没问题）。
- `BRAIN\scratch\extra_prompts_bench\p2_nippon__moss20_8s_r16.png` / `..._ref25_fp8.png`：Prompt #2、832×1248 的 PC 参考，清晰和风少女；手机 832×1248 fast 糊。
- `ROUND1\pc_p2_fhd\p2_fhd_p8_5of8_pc.png`：本线程用 `sim_npu_full_e2e` 思路跑的 Prompt #2 FHD W8 模拟，**输出纯噪声**（`pc_p2_fhd.log` 显示 `[DONE] dit=650.2s lat_std=1.359`；同脚本的 `pc_ablation` 参考正常，但 p2 的 TE/W8 模拟可能有输入不匹配或 GPU 显存压力；在修复脚本前**不要当画质 oracle**）。
- 注意 `moss_accel_default_roundtrip.png` 是未做 5of8 缓存/未做 W8 的对照；手机当前默认 W8+5of8。

---

## 6. 下一线程建议的技术路线（按优先级）

### Step A（最高优先）：修复 fast DiT 的 attention 数值（画质）

**首选方案：FlashAttention 式归一化 P（每行每 tile 归一化）**

在 `softmax_tile_to_u8()` 中把：
```text
P_u8 = round(255 * e)        // e = exp(score - localmax)，未归一化
```
改为：
```text
lt = Σ_k e_k
P_u8 = round(255 * e_k / lt)      // 该 tile 内概率，和≈1
```
（因此当前先 max、再 exp+sum、再量化；需要第三遍遍历 tile 的 exp 值，或保存 exp 后再量化。当前 `softmax_tile_to_u8` 的 exp 与量化在同一个循环，需拆开。）

在 worker 的循环中：
- softmax 得到 `lm`（tile 最大值）、`lt`（tile 指数和）。
- 令 `b = exp(lm - nm)`，`a = (old<=-1e29)?0:exp(old-nm)`，`nm=max(old,lm)`。
- `rsum[m] = rsum[m]*a + b*lt`。
- 存 `beta[m] = b*lt`（注意与“在线 softmax 归一化”配套）。
- PV 模型输出 scale 改为 **2/127**（`pv_out_mul=2.0f`），因为 P/255 是概率，PV 输出 real_FC = 加权平均 of V/max_abs_V ∈ [-1,1]；±2 有裕量且比 ±16 细 8 倍。
- PV 反量化/合并：`o_tile_avg = (o_centered) * pv_out_mul * v_sc[d]`（仍按原代码 `b = beta[m] * pv_out_mul`、`o_acc = a*o_acc + ...`，其中 `beta` 已含 `lt`）。
- 最终 `output = o_acc / rsum`。
- 该方案不需要按序列长度调 PV 范围，理论上消除饱和和长度依赖。

QKT：
- 保持 QKT 输出 scale ±64 目前诊断 `s_sat=0`，logit_absmax 最高 ~35；后续可试 ±48（更好精度）但要再跑诊断确认所有层/prompt `s_sat=0`。
- 如果归一化 P 后 640 仍不够清晰，再考虑 QKT 自适应 scale/多 scale 模型，或压缩 P 的第三遍 CPU 开销优化。

诊断与验证顺序：
1. 先 640×1280 Prompt #2 4 步与 **`ROUND1\vulkan_640x1280_p2_s4\output.png`** 目检对比（Vulkan 为清晰对照）。每步把 `attn_pv_range` 的 `pv_sat` 确认到 0、`pv_real_max` 明显缩小。
2. 384×672 8 步 Prompt #2/猫回归，确认没回归。
3. FHD 1088×1920 Prompt #2 与白西装 prompt 8 步，再跑 prompt #1/#3。
4. 目前 `pixel_healthy`/`clip_pct` 无法发现糊化，self-check 必须看图（read_file/read_image 目检）+ trace。
5. 可能需要移除/收窄诊断采样（尤其 `li%8` 扫描对速度有少量开销）；目前 Source 里 QKT 64/PV64 是实验状态，最终要换成归一化后的 PV2 与确认过的 QKT 范围。

备选：
- 如果归一化 P 后画质 OK，但速度不够，保留归一化 P（精度更高）并把 softmax 拆成 3 遍的 CPU 代价用 §Step B 的重叠/并行抵消。
- 若不想改归一化，另一条路是让 PV 输出 scale 自适应（多编译几个 scale 的 PV 模型按 tile/head 选择），但实现更复杂、容易选错范围；优先归一化 P。

### Step B：速度目标 ≤300 s

现状：5 个计算 pass 的 dense attention 在 FHD 下约 536–543 s 端到端；仅靠 T8 没用。方向：
1. **先测过归一化 P 后的每 pass 耗时**（可能因 3 遍 softmax 变慢）。
2. **真正重叠 CPU softmax 与 NPU**：
   - 目前 8 个 worker 仍可能锁步：NPU 需 ~4 路并发才饱和（T4 330 ms vs T1 2052 ms vs T2 531 ms；T8 不更快）。
   - 可做**错相启动**（每 worker 起始延迟约 1–3 ms，使 ~4 个在 NPU、~4 个在 CPU）或**软件流水**：
     - 用 `ANeuralNetworksExecution_startCompute` + `ANeuralNetworksEvent_wait` 异步 issue QKT/PV（API29+；engine 动态 dlopen 需要补符号），在 NPU 计算时做另一 job/tile 的 softmax；
     - 或拆 QKT/PV 与 softmax 到不同线程的流水队列，保持 NPU 队列始终 ≥4。
   - 目标：attention core 墙钟从 ~55 s（FHD）/10.5 s（640）压到接近 NPU 下界 28–30 s（FHD）/约?；注意 8 worker 要检查内存（每 worker 一份 s/p shm）和 thread 数。
3. **减少计算 pass**：当前 `reuseStep` 是 8 步里只跳过 `si==3,5,7`（5 个计算 pass，const 复用 prevPred）。若能把计算 pass 降到 4 个并保持画质，总时间约乘 0.8；但这属于加速策略改动，必须先做高质量自检（至少 384 → 640 → FHD 的 3 prompt）。可先在 384/640 试不同 skip 集合，并和当前 5of8 的输出并排看；PC 的 5of8 const 相对无缓存已 MAE 6.56/PSNR 23.61（旧 handover 接受），4of8 风险更大。
4. **VAE**：并行 VAE（当前 `VAE_WORKERS=2`）在 640 上没看出明显收益；需测 FHD 的 `vae_ms` 与 GPU 并行度。可尝试 3/4 worker 或更大的 VAE tile（需重新导出模型）或与其它阶段重叠；注意并发 forward 可能线程不安全/抢 GPU。
5. **线性**：把 Q/K/V、FFN up/gate 的四个 slice、FFN down 两半合并成 job 队列减少每层 ~11 次 barrier 与负载不均（参考旧 `bench_npu_full_layer` T6 比 T4 线性快 ~11%：608→539 ms/layer），同时注意线程与权重拷贝（每线程独立 sw 是为规避 mtk-neuron_shim 并发共享权重死锁，不能改成共享权重内存）。
6. **TE**：~23–28 s（8 个 Qwen chunk 顺序）。可考虑缓存提示词（已有）、更快的 TE 路径/量化，但不要用预置评测 prompt 缓存作弊。
7. **Vulkan**：用户提示可评估，但实测 640 4 步 DiT 617 s，速度远逊；若只把它作为质量对照或未来 offload（如 attention 到 GPU）需要另做研究。不要用 CPU。

**现实预算提示**：即使 attention core 达到 NPU 下界 ~28.7 s、linear 25 s、elem 4.5 s，5 pass ≈ 291 s + TE/VAE ~53 s = 344 s；要 ≤300 s 大概率必须减少计算量（4 pass 或更少 attention）和/或大幅提高 NPU 实际吞吐，不能只靠小修小补。

### Step C：主动自编译 LoRA（已写代码，待验证）

- 进入 App 后 `/health`，用 `/loras/toggle` 或设置切换 `active_loras`（例如把 `moss_accel_default` 关掉）触发 `scheduleW8CompileIfNeeded()`；观察 `/health.downloading=true`、`download_text/download_percent`，等完成后检查 `files/at2i/vk/compiled/dit/moody-moss-mix-v4-1/dit_w8.sig` 变化、`dit_w8.bin` 重建（4.76 GB）。这一步会重生成 W8 缓存，注意要预留时间。再次开启 accel 会再编译一次；当前只有一个 `dit_w8.bin`，**LoRA 关/开之间切换不是零重编译**（用户“关闭即零开销”约束尚未满足，若要支持需按 LoRA 配置分文件/多缓存，或接受重编译；目前只实现了主动触发）。
- 检查 `vkJobActive` 与 `generateVulkan` 竞争：主动编译时 `running` 字段为 false、`downloading` 为 true；并发 POST 会返回 409“已有任务正在运行”。取消路径/失败后的 dirty 清理要实测。
- 与生成串行：编译完成后 `vkMode=idle`，`vkPhase=done`，`vkLastError` 清空；成功后 W8 sig 写入 `ensureDitW8Cache` 内部完成。

### Step D：验收与收尾（未开始）

- 3 条 prompt FHD 8 步 LoRA ON 端到端 ≤300 s（trace `total_ms`），自检（图像 + trace）。
- FHD LoRA OFF 回归 + 384×672 回归。
- `scripts/check-all.ps1` 全绿（改完代码后尚未跑；旧结果 291 passed, 9 skipped）。
- 不 commit / tag / push。
- 收尾：清理 `/data/local/tmp/goal_bench`、`svc power stayon false`、关闭持久 adb；保留手机编译缓存；把结果与下一步写回本 handover。
- 当前 APK/源码是实验状态；若下线程先要一个可回退的已知点，建议先把 QKT/PV scale 改回 32/16、kThreads 改回 4，再重跑 384 确认，再开始归一化 P 修复。

---

## 7. 下线程冷启动清单

1. 重设 `ADB_VENDOR_KEYS`（双密钥），用 `run_in_background` 启动 `adb nodaemon server`；`adb devices` 确认 `HYWGSOFQDU9HBY8T device`；`svc power stayon usb; input keyevent KEYCODE_WAKEUP`。
2. 读本 handover；`git status --short` / `git diff --stat`；确认源码仍是 QKT64/PV64/T8/online/VAE2/proactive 状态；决定是否先回退实验常量。不要 reset 丢弃旧 handover 的 53 个 dirty 文件。
3. 选 Step A（归一化 P → PV ±2）实现；`powershell -ExecutionPolicy Bypass -File scripts\build-apk.ps1 -Debug`；`adb install -r -g artifacts\at2i.apk`；等 App 就绪（4–6 s，或重试）再跑 `ROUND1\phone_job.py`。
4. 用 640×1280 Prompt #2 4 步对照 Vulkan 清晰图，并看 logcat `attn_qkt_range/attn_pv_range`；然后 384 回归 → FHD 三 prompt + 白西装 prompt → LoRA OFF；再按 Step B 速度优化。
5. 每次改动后至少目检关键图；`pixel_healthy=true` 不可信；`clip_pct` 只算线性输出，不含 QKT/PV 饱和。
6. 结束时清理设备临时目录、还原 stayon、关 adb、保留缓存、更新本文件；不 commit/tag。
