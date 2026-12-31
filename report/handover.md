# `local-t2i` 交接文档（2026-12-30 最终收尾）

## 0. 当前状态

- HEAD 仍 `2daf767`；全部 Phase 2 + item 8/9/10/11/13/14/16/17/18 改动在工作树未提交、未推送；无新规划文档。
- 最终 Debug APK：`artifacts/at2i.apk` sha256 `803f218d51fc738e1d22a5597ee0bbe236d9cf6f74b908e6fcbfccaeebbc2f45`（150,142,404 B，22:49 构建，含 QA P2 #4/#5、恢复卡两条 UI P2、ModelStore job_note 文案；源码/APK 一致），设备已装（base.apk sha 一致；pid 8757；`assets/index.html` 与工作树一致 199,287 B，sha256 c09ee334…）；6f82c21e/73c950a7/966e90e2/6337c528 为迭代版本。QA 对 6f82c21e 后端 P2 快验 PASS；803f218d 恢复卡 394×806 快验全 PASS（360×780 真机视口固定无法改，设计器 Playwright 六组全 PASS/余量 27.2px）；设备空闲 31.7°C。
- 离线：`python scripts/check.py` 全绿；全量 `python -m pytest -q tests` **443 passed, 9 skipped**（452 collected；README 已校准 452 例；22:21 在源码 P2 小修后复跑通过）。
- 已完成：item 9（真随机 seed/SecureRandom 回传与严格复现；生成只落 APP 画廊 + sidecar；系统相册仅显式 `/save`/bridge，内容寻址去重；分享走 cacheDir ContentProvider 不写相册；`/gallery` 元数据/?favorite=1/`POST /gallery/favorite`；APK 与 serve.py 对齐）；item 10（前端串行 4 次抽卡、收藏库与复现字段、NPU JSON 解析/tier-aspect/LoRA 元数据/use_loras、progress seed null、serve.py /save 无 shared 503）；QA P1 补丁（A2 长耗时确认按 1/4 张总预估，longRunEstimate 取 eta 与 FHD 参考的较大值，FHD refFhd 不乘面积比；恢复卡只恢复提示词不改设置；预编译文案去 CPU/NPU W8）；item 13（640 8 点 + FHD S4_4 1204.06s / S4_8 1583.53s 实测、质量代理、帕累托表与 QUALITY_PRESETS 已合入）；item 14 引擎文案名实按 QA 更正（去噪 activeComponent「NPU Fast DiT · 去噪」，TE/VAE/初始化 Vulkan GPU；性能页 simpleNote 分阶段；B2 提示「DiT 使用 NPU Fast DiT（MediaTek NNAPI），文本编码/VAE 使用 Vulkan GPU」；完成提示「NPU Fast DiT + Vulkan GPU」；开发者 NPU 卡片标明 NPU Fast DiT 去噪；settings 加 fast_dit_ready，Vulkan 响应加 actual_backend/fast_dit）。
- 关键注意：`SystemTelemetry.hasUsableNpu` 只认 Qualcomm；本机 MediaTek NNAPI FastDiT 必须按 `NativeFastDit.isAvailable() && rawDitFile != null` 判断，切勿再绑 `hasUsableNpu`（否则 640 从 ~80s 退化到 ~235s）。
- 产物：`.scratch/pareto/{matrix_640_results,fhd_results,quality_640,judge_640,pareto_summary}.json`、`artifacts/experiments/pareto_640_*`/`pareto_fhd_*`、`artifacts/smoke_item9_10/`、`artifacts/item9_inventory.txt`。
- QA 最终结论：23a52834 的 A2 定向回归三条全部 PASS（单张 70–75 分钟确认、4 张约 4.7–5 小时文案、512 短任务不弹；预编译文案无 CPU/NPU W8）；1511/D907 其余 P1 与契约项已 PASS。
- item 14（6337c528）QA B1/B2/B4 文案五条全部 PASS：性能页 simpleNote「DiT 去噪由本机 NPU（NPU Fast DiT，MediaTek NNAPI）完成，文本编码与 VAE 由 Vulkan GPU 完成…」；进度实测「Vulkan GPU · 文本编码」→「NPU Fast DiT · 去噪」→「Vulkan GPU · VAE 解码」；完成提示「NPU Fast DiT + Vulkan GPU」；B2 engineHint/engineFixText 新文案且 Hexagon NPU 仍置灰+改回自动适配；开发者视图 NPU 卡片标题「NPU 神经处理单元（NPU Fast DiT 去噪）」+ 注释生效；/settings fast_dit_ready=true。
- 未决/遗留（截至 2026-12-30 22:29）：**2K S4_4 9:16 在 73c950a7 上两次复现 OOM（22:10、22:18；~45s、TE 结束进入去噪时，`java.lang.OutOfMemoryError: Failed to allocate a 130547731 byte allocation`，Executorch `Tensor.allocateFloatBuffer` / `DirectByteBuffer`，Java heap footprint ~513MB / growth limit 536870912，设备 MemAvailable ~7GB；见 `tier_2k_S4_4_9x16/progress.log` 与 logcat）——当前 2K 档仅 turbo 可用，S4_4 需改内存/张量分配方案后再测。** FHD 无偏（B25，预计 60min+）未测；FHD 大图盲评未完成（客观指标+640 盲评已覆盖）；`/save` 非 PNG base64 未强校验；预编译后台期间点出图提示仍为「已有任务正在运行」（P2）；失败/取消的缓存文案仍含旧 NPU W8 字样（P2）；词元化阶段显示「CPU · 词元化」（P2）；顶栏状态仍只写「Vulkan GPU 就绪」未提 DiT 走 NPU Fast DiT（P2）；阶段切换瞬间 UI 状态行滞后一拍（P2）；恢复卡两条 UI P2 已修入 803f218d（QA 394×806 PASS，360×780 仅设计器 Playwright 覆盖）；QA 已撤回 customGearNote 误报；旧 sidecar tier_label 归一与 fast_dit 口径已在 6f82c21e QA PASS；未提交/未推送。
- item 17/18：item 17 已对齐 5 档×7 比例 Vulkan 尺寸（UI/Python/Java 三路一致，2K 9:16=1328×2048）与非法 tier/aspect 400、响应/异步响应/sidecar/gallery/progress/trace 的 aspect+tier_label、gallery item.aspect 缺省按 width/height 推导+回落 store.aspect（legacy 1:1）、serve.py 推导对齐；item 18 UI 8 项+P2 打磨（张数拉杆 1–8 串行、长耗时按 N 倍、取消后立即改张数、整批用时、缩略图不裁剪、页签/chip 触控 48px、键盘 focus-visible、无偏文案、复现回填种子+锁 1+aspect、notice 自动消失、档位短名全端统一 512 快速/768 均衡/1K/FHD/2K）已入最终包。
- item 19（QA 终验）：在 966e90e2 上首用者真机终验 8 项全 PASS、无阻塞缺陷（evidence/item19-final-report.md、item19-addendum.txt）；在 73c950a7 快验 6 PASS + 2 非阻塞 P2（页签 44×48、键盘 focus-visible、复现回填种子+张数锁1+aspect 请求体、整批总用时、档位短名全端一致、后端 aspect 回落、非法参数 400 均通过）；证据 evidence/regression-73c950a7.md。803f218d 恢复卡快验：394×806 全 PASS（360×780 未在真机复核）。
- item 16（大规模档位矩阵）已完成 **26 个有效实测点 + 2 个 FHD 复用点**（2026-12-30 22:20，最终 status=partial 因 2K S4_4 失败）：核心 1:1 12 点（512 快速 512²：turbo 75.59s / S4_4 182.49 / S4_8 233.24 / B25 640.61；768 均衡 768²：108.76 / 318.40 / 361.02 / 1137.68；1K 1024²：187.39 / 527.73 / 664.04 / 2056.92；ΔE/PSNR/SSIM 见 summary）；混合比例 12 点（768 均衡×turbo 6 个非 1:1 比例 106.43–115.90s + 1:1 核心点、768 均衡4+4 4:3 325.30s/16:9 301.21s、1K×turbo 4:3 194.54/3:4 175.94/16:9 194.83/9:16 185.47s，尺寸按 UI computeDims 对齐）；FHD 极速 455.19s（9:16 1088×1920，out 3,663,202B sha16 291832a6a5f27ab2）；2K 极速 690.94s（9:16 1328×2048，out 4,594,595B sha16 9b4318965af34725）；FHD S4_4/S4_8 复用旧 21CC5CB8 数据（1204.06/1583.53s）。build_sha：512=6337c528、768=966e90e2、1K 起=73c950a7（item17/18 仅元数据/UI/校验，运行时等价，逐点记录；最终包 6f82c21e 仅后端 P2 小修），逐点记录。温度 39.9–45.9°C（≥41°C 自动冷却至 40–41°C 再跑；混合比例点耗时仅参考）。未测/失败：2K S4_4 两次均 OOM（130,547,731B 分配，见上；**2K 仅 turbo 可用**）；FHD B25（预计 60min+）未跑；2K S4_4（失败）/S4_8/B25 及其余混合比例组合未测。数据 `.scratch/tier_matrix/{tier_matrix_results.json,tier_matrix_summary.json,tier_matrix_summary.md}`、副本 `artifacts/experiments/tier_matrix_summary.json`；早期 640×640 数据在 `.scratch/pareto/` 与 `artifacts/experiments/pareto_*`。

# `local-t2i` 交接文档（2026-12-29 第三次交接会话收尾，02:xx 上下文膨胀终止）

> 旧版交接见下一节（本文件后半部分，含前两次交接的实测数据、设备血泪教训与命令速查；部分 v3 数据已过时，以本节为准）。

## 0. 一句话状态

设备仍被锁屏（安全锁屏，无法用 adb 解锁），通过**屏上保活循环**维持 adb 可用；本次把「同 seed 不可复现」的根因定位并修复（down 两半累加顺序不确定 → 加 `chunk_h0/chunk_cv` 固定先 hk0 后 hk1），输出已可逐字节复现；4-step LoRA 默认化/旧 8-step 剔除的代码改动已做、旧 LoRA 文件仍在设备待删；O+norm2、up+SiTU 融合已落地并通过 640 校验（与旧输出同字节）。**FHD ≤300 s 仍未达成**：v5 状态实测 P2 缓存 TE total 293.0 s（新鲜 TE 折算 ~317.8 s），之后版本在 FHD 上出现 attention NPU 线程时间异常升高（41.5→60–66 s/pass），尚未隔离是当前源码的 `PassShapes` 重构/codegen 还是设备功耗/温度状态，下一步需 A/B 定位。全部改动未提交，离线 `check.py` 全过、`pytest` **302 passed / 9 skipped**。

## 1. 本次会话最重要的发现（务必先读）

### 1.1 设备冻结/掉线的真正触发条件：锁屏后 Doze 冻结 app + adbd 假死

- 设备当前是**安全锁屏**（`dumpsys trust`: `deviceLocked=1`；`wm dismiss-keyguard` 无效）。屏幕在锁屏界面约 10 s 无真实用户活动就回 Dozing；Doze 后 HyperOS 冻结 app（`/proc/<pid>/task/*/wchan=do_freezer_trap`、`HeapTrimTask: likely unfrozen (delay=131s)`），同时 `adb shell` 与 adb forward 一起假死约 20–25 分钟才恢复（此前误判为 FileFdOffset 引起；FileFd 仍禁止重开，但真正触发是休眠）。
- **保活方法**：设备侧循环注入真实菜单键事件，`i=0; while ...; do input keyevent KEYCODE_MENU; sleep 5; i=$((i+1)); done`（先 `KEYCODE_WAKEUP`）。`KEYCODE_WAKEUP` 单独只维持 ~10 s，且隔 8 s 重复也不行；循环发 `KEYCODE_MENU`（每 3–5 s）可让 `mWakefulness` 持续 Awake、adb 保持响应。注意 `input` 每次会起 Java 进程，不要同时跑两个循环（曾同时跑 5 s + 3 s 两个循环，性能明显异常）。
- 本轮已用 detached 方式启动一个 5 s 间隔、1800 次的保活循环（约 2.5 h 后自停，见 `.scratch/antigravity-5503bb52/start_light_wake.py`，先 wakeup 再循环）。新会话若 adb 还能用就复用/重启该循环；若已经睡眠假死，只能等 20–25 分钟自恢复（不要反复 `am start`/logcat 长命令）。
- `VkPipeline` 已给 generation 加了 `SCREEN_DIM_WAKE_LOCK | ACQUIRE_CAUSES_WAKEUP`（`NodeServer.acquireScreenWakeLock`，只在 `runVkJob` 期间持锁，finally 释放）；`MainActivity.onCreate` 加了 `FLAG_KEEP_SCREEN_ON`（window flag）。但**锁屏上 Activity 不可见，仍需外部 MENU 循环保活**；真实解锁使用场景下这两个 flag 有效。

### 1.2 同 seed 不可复现的根因与修复（已修）

- 现象：同一 APK 连续跑 640 P2（seed 42, steps 4, turbo, cfg 1.0）两次，输出 PNG MAE ~10.9（PSNR 21 dB），`stem_xC` 完全相同但 `dit_c4_xC`/`latents_step1` 不同；逐层 FNV hash 定位到 **layer 0 之前的输入/各阶段一致，唯独 down 阶段后 `x_inout` hash 不同**。
- 根因：`down` 阶段两个 half（`hk=0/1`）由不同 worker 并发把 `dequant+gate` 结果 `+=` 到同一 `x_inout` 行，只用了 `chunk_mu` 互斥，**float 加法顺序随线程调度变化**，1 ULP 差异经后续 41 层与下一步扩散放大成整图差异。
- 修复（已写入当前 `at2i_fast_dit.cpp`）：down post 对每个 chunk 用 `chunk_cv[j]` + `chunk_h0[j]` 强制先 `hk=0` 后 `hk=1`（hk0 加完置位并 notify，hk1 等待置位后再加）。无死锁：`total_dn=2*n_lin_chunks` 分组保证 hk0 恒在 widx0/1、hk1 恒在 widx2/3。
- 验证：修复后 640 P2 单次/多次/hash 调试/不同构建输出**逐字节一致**（668077 字节，sha256 前 12 位 `4adf24db74fe`，对应 `artifacts/experiments/v8_640_a|b`、`v9_640_a`、`v9b_640`、`v10b/c/d_640`、`v11_640` 全部相同）。这也满足项目同配置可复现/PSNR 口径。

### 1.3 已实现并通过 640 输出字节一致性校验的性能/结构改动（当前工作树，未提交）

- **attention owner 队列 + 工作窃取**：`kAttnLanes=12`、`npu_q[4]` 按 `slot%4` owner 排队，worker 优先 own 队列、空时扫描其他队列；每 lane 独立 `FcComp/exec/shm`（独立 compilation 防 HAL 崩溃红线不变）；8 CPU 线程 + 4 NPU 线程（`kThreads=12`）。
- **注意力形状**：`mq` 对 FHD 取整 2880（`s_pad*10 >= cap*9` 且 `ceil(S/2880)` 场景）；`kt_img` 公式保持 2880 上限（P2 2752）。`kt_img=4096` 实测在 fcbench 更好但 app 内 640/FHD attention 慢 ~9%，已回退到 2880 公式。
- **权重预取双缓冲 + exec 缓存**：`w_qkv[2][3]/w_o[2]/w_up[2][4]/w_dn[2][2]` 约 226 MB ashmem，后台 `std::thread weight_thread` 拷贝，`w_consumed/w_ready` 窗口 8 job；`FcDoubleSlot` 按 `(w_mem,w_off)` 缓存 ≤16 对 exec（不再每层 `execCreate/execFree`）。实测 `lin_waitw_ms`≈0，P2 预取等待可忽略。`prepare_weights` 已删除。
- **O + norm2 融合阶段**：O 阶段改为 `wave` 分波 12 线程三阶段（prep 按行 3 分片量化 / NPU `run_n(wave)` / post `dequant_add + rmsnorm_mod norm2` 写 `y_q_img,y_sx_img`），删除独立 `fused_rmsnorm_prequant(norm2)`；`o_valid` 与 pad 行清零处理保持不变。注意：这是 640 下 `lin_o` 略快的原因。
- **up + SiTU 融合阶段**：up 4 个 slice 槽位按 chunk 循环（每次 `run_n(12)`：tid0-3 跑该 chunk 的 4 个 slice NPU 输出到 `so[j&1]`，tid4-7 对上一 chunk 的 `so[(j-1)&1]` 两两（hk/hk+2）直接做 `moss_situ_quant_half_chunk_i8_row`（int8→fp16 舍入→f32→SiTU→int8 量化）写 `dn_q_img/dn_sx_img`，tid8-11 预拷下一 chunk 输入到 `si[(j+1)&1]`）；删除了 `up_hidden/up_gate` 两个 135 MB fp16 workspace 与独立 `fused_situ_prequant`。数值经 640 输出字节一致验证与旧路径等价。
- **VkPipeline**：`acquireFastDitModules` 按 `ckptId|quant|文件 length+mtime` 跨 run 缓存 stemMod/headMod（模型重编/换模型自动销毁重建）；`HALF_TABLE` 65536 查表替换逐元素 halfToFloat；`startFastDitPrepare`/`NativeFastDit.nativePrepare` 的**异步预编译池已实现但 Java 调用已暂时禁用**（`disable_prepare.py` 已把 TE 命中/未命中两处调用删掉，并恢复 `fastDiTLoad` 里同步 `nativeOpen`；C++ 的 `PassShapes/compute_pass_shapes/fast_dit_prepare` 与 JNI/Java 声明仍在，`nativePrepare` 目前未被调用）。异步预编译原意是把 `ensure_pools` 3–4 s 藏进新鲜 TE，但 640 `pools_ms=0` 确实隐藏成功；尚未确认它与 FHD attention 慢是否有关。
- **head-warm 线程已回退**（在 `runDitStep` 首个 fastdit pass 并发预热 `head.forward` 的实验删除）。
- **LoRA 剔除代码已改**（旧 8-step 默认移除）：`ModelStore.DEFAULT_ACCEL_LORA = "moss_image_sft_4step_v2.0_rank1"`；`index.html` 去掉 `moss_accel_default` 分支/特判，`recommendedStepsForAccel('hybrid')` 改为 `fourStepLora ? 4 : 8`，hybrid hint 改「自动联动加速 LoRA 与 4 步」，加速名检测保留通用正则；`NodeServer` hybrid 默认步数同改；`tests/test_vk_compiler.py` 断言同步。设备仍保留旧 `moss_accel_default` 文件（active_loras 当前仅 4-step），待实测对照后通过 `POST /loras/delete {"name":"moss_accel_default"}` 删除。

## 2. 实测数据（均为 4-step rank-1 LoRA，P2 prompt，seed=42，turbo，cfg=1.0）

| 构建/目录 | 分辨率 / TE | 总耗时 | 每 pass 关键分解 |
| --- | --- | ---: | --- |
| `v5_fhd_p2_r1`（融合前最优，缓存 TE） | FHD / te=0 | **293,033 ms**（VD 27.4 s；pools 3.02 s；step1-4 total 71.9/63.5/65.5/64.5 s） | pass 61.5/62.7/64.7/63.6；linear 16.0–16.5；attn_core 41.5/42.3/44.0/43.1；elem 3.06–3.25；qkt+pv thread-time 155.8–162.7 s；`mq=2880, kt_img=2752, m_img=2176, chunks=4`；VD 27.4；新鲜 TE 折算总 ≈ **317.8 s**（TE 23.6+token 1.5） |
| `v9_fhd_p2_cold`（融合+确定性+LoRA 改，冷启新鲜 TE） | FHD / te=22,980 | **411,428 ms** | pass 81.9/88.3/88.5/88.5；linear 20.1–21.1（up 10.5–11.5、dn 3.88–3.94、qkv 3.78、o 1.90–2.01）；elem 0.39；**attn_core 60.3/65.6/66.0/65.8，qkt+pv thread-time 227.9–250.4 s**；pools_ms=0；峰值功率 4335 mW，avg 1600 mW |
| `v10_fhd1`（当前构建，1 步诊断，TE 命中） | FHD / te=0 | 125,231 ms（VD 26.7） | pass 87.9；linear 20.1；attn_core 66.2；qkt+pv thread-time 250.8 s；softmax 194.1 s；pools 3.52 s；avg_power 1449 mW |
| 640 系列（确定性修复后） | 640 / 768 tier | 单次 total ~49–85 s | v8_640_a/b（融合+确定性，构建早于 prepare 重构）：pass 10.2–10.5，attn_core 2.72–3.0，qkt+pv 9.6–10.8，linear 6.8–7.2；v10d_640（当前源，异步 prepare 已禁用）：pass 9.7–9.9，attn_core 3.30–3.35，qkt+pv 12.2–12.6，linear 5.9–6.0；输出全部与 v8 字节一致 |

- 关键未解异常：**FHD attention NPU（qkt+pv）线程时间从 155.8 s 涨到 228–250 s（+46–60%）**，同时线性 NPU 只 +10%；avg_power 从 2722 mW 降到 1449–1600 mW，但 `dumpsys thermalservice` 报 `Thermal Status: 0`、SoC/NPU HAL 温度 ~42 °C、电池 36–38 °C（阈值 85 °C）。640 同时段也 attention +20–30%、linear 反而 -15%，单次 pass 总和相近（~9.7 vs 10.3 s）。可能原因二选一，**尚未隔离**：
  1. 源码差异：v8→v10d 之间 C++ 只加了 `PassShapes/compute_pass_shapes/fast_dit_prepare` 重构了 `fast_dit_run_pass` 形状计算（数值与实际形状日志完全一致，pools_ms 恢复同步）；怀疑巨大函数 codegen/寄存器分配变化影响 attention 热循环；`C:\Yet\Playground\.scratch\antigravity-5503bb52\patch_inline_shapes.py` 已写好（把 run_pass 恢复成内联形状公式、保留 `fast_dit_prepare` 供以后用），因上下文终止**尚未执行/编译/验证**。
  2. 设备功耗/温度或后台状态：长时间屏幕保活 + 充电/连续 FHD 基准后 avg_power 明显降低（像 NPU 降频/限功耗），但 thermal status=0 不支持硬温控；注意 v9 FHD 冷启时电芯 28.5 °C 起步仍从 step1 就慢，偏向源码/构建差异，但未定论。
- 下一步隔离实验：先跑 `patch_inline_shapes.py` → 重建/部署 → ① 640 两连跑看 attention 是否回到 ~2.7/9.8 s 且输出字节仍 `4adf24db74fe`；② 冷却/轻保活下跑 FHD P2（冷启新鲜 TE、正确 request 绝对路径）看 total 是否回到 ~300–318 s。若仍慢，再考虑临时回退 fusion 的 A/B（或与已保存的 v5 数据对照，注意 v5 源已不在工作树，只有 git/session 记录）。

## 3. 当前设备与工作区现场

- 设备：REDMI K80 Ultra（`HYWGSOFQDU9HBY8T`，MT6991，16 GB，Android 17），**锁屏安全锁**（无法 adb 解锁）；电池 100% 充电，22:48 电量温度 36.4 °C、HAL SoC 41.9 °C；`/data/local/tmp` 已清理只剩 `dalvik-cache`；当前安装 APK 是 `artifacts/at2i.apk`（22:47:27 构建，含当前工作树全部代码；`headWarm` 已回退、异步 `nativePrepare` 已禁用）；app 进程 22:48 为 pid `30106`、idle；active_loras = `['moss_image_sft_4step_v2.0_rank1']`，settings accel=turbo steps=8（run_safe 每次显式传 steps=4/cfg=1.0/accel=turbo）。
- 设备侧保活：22:4x 启动的 detached `KEYCODE_MENU` 5 s×1800 循环（`.scratch/.../start_light_wake.py`）；若下会话发现 `adb shell` 超时（假死），先等 20–25 min 或让用户解锁/唤醒；不要反复 `am start`、不要在生成期间跑 `adb shell logcat`。
- 工作树（`C:\Yet\Playground\local-t2i`）**全部未提交**：上一会话的 15 M + 2 新测试，加上本会话新增 `MainActivity.java`、`NodeServer.java`、`NativeFastDit.java`、`at2i_fast_dit.hpp`、`at2i_fast_dit_jni.cpp` 等修改；`report/handover.md` 本文件最上面新增本节（旧内容保留在下面），`README.md` **第 55 行仍写「8 步加速缓存 / 8 步加速 LoRA FHD 约 412 s」已过时，需改为 4-step 描述（且别把本机实测数字/私有事实写进 README）**；`report/release-*.md` 未改。最后运行：`python scripts/check.py` 全过（NO-COMMENTS 122/0、DOCS 10、BUDGET 10、HYGIENE 2、TRACKED 223、HOOK OK），`python -m pytest -q tests` **302 passed, 9 skipped**（35.5 s，需 Git bash 在 PATH，TEMP/TMP 指向 `artifacts/test-tmp`；跑完 `artifacts/test-tmp` 已删）。
- `.scratch/antigravity-5503bb52/` 新工具：`start_light_wake.py`（启动/验证 5 s MENU 保活，detached）；`restart_app.py`（force-stop→start→health/settings 摘要）；`deploy_start.py`（force-stop→install -r -g→wakeup→start→health）；`run_safe.py`（新增 `external_wake=1` 跳过自身 3 s 循环、默认仍自带 3 s 循环；默认还带 on-device 3 s MENU loop，`KEEP` 说明见文件）；`patch_inline_shapes.py`（待执行）；`fix_bench2.py`、`bench2/detprobe/benchp1`（fcbench 扩展与 NPU 确定性探针，所有设备端二进制已删）；`handover_before_final.md`（本次改写前 handover 备份）。
- 重要操作提醒：**所有 `run_safe.py` 调用必须显式给 `workdir=C:\Yet\Playground\local-t2i` 或用绝对路径 request/out**（前两次漏 workdir 导致在 Playground 根写 `artifacts/` 且把请求路径当 prompt，已删除根残留）；FHD 运行期间/之间用同一进程（TE 缓存/模块缓存）或 force-stop+start 冷启可分别测缓存/冷启；`run_safe` 轮询超时后若设备假死不要重试，等 adbd 自恢复。

## 4. 仍未完成（按验收优先级）

1. **FHD 3 条 prompt 冷启新鲜 TE 均 ≤300 s 且无可见晕染**：未完成速度门。先按 §2 隔离 attention 回归；v5 状态最好成绩为新鲜 TE 折算 ~317.8 s（P2），仍需再省 ~18 s（候选：O/up 融合已实现、down 顺序修复后应不慢于 v5；如融合 FHD 实测仍慢需回退/优化；pools 异步隐藏已写但禁用待验证；head warm 已回退；VAE 27 s/新鲜 TE 23.6+token 1.5/stem+head 首次编译 ~7 s 为固定成本）。三条 prompt P1/P2/P3 的 `valid_text` 分别为 384/87/247，P1 text tile 更大注意时间差；最终需 P1/P2/P3 三图目检无晕染（参考 `artifacts/experiments/dsh_final_fhd_p1|p2|p3/request.json`，V1 参考 `dsh_aa_e_fhd_p2`、`dsh_a_640_s8`，投诉原图路径见旧 handover §6）。
2. **按实测剔除较弱加速 LoRA**：代码已默认 4-step 并移除旧 8-step 引用/UI 分支，但还需做一次受控 640 对照（4-step 4 pass vs `moss_accel_default` 8-step 5-of-8，同 prompt/seed/量化/温度，通过 `/loras/toggle` 切换；注意切换可能触发 W8 合并缓存编译且生成中禁止 toggle），记录速度/画质后，用 `POST /loras/delete {"name":"moss_accel_default"}` 从设备删除旧文件（不要卸载/清数据），并把对照数据写入 report/。
3. **hybrid 档（Q9）**：代码已改为 4-step LoRA 下 hybrid 默认 4 步（`isStepCfg` 前 2 步双路 CFG→后 2 步单路，共 6 pass），需真机跑一次 640（`accel=hybrid steps=4`）确认无异常/不爆内存，记录结论（FHD ≤300 验收针对 turbo/4-step 路径，hybrid 为画质备选）。
4. **GitHub 自托管剩余**：`assets-lora-v1` 资产 URL 已实测 `scripts/fetch-models.ps1 -Id moss-image-sft-4step-v2-rank1` 下载成功（9377240 B，SHA256 `766d7696...1fbf8` 校验通过）；`build-apk.ps1` 本地无 safetensors 时仍跳过打包，是否改为构建期自动下载按用户 Q7 决策（注意离线构建测试）。
5. **UI 真机复验**：Phase 1 UI 之前已验收；本会话 `MainActivity` 仅加 `FLAG_KEEP_SCREEN_ON`，`VkPipeline`/`NodeServer` 加了缓存/预编译/唤醒锁逻辑（未改变进度接口）——但设备为安全锁屏、无法操作 WebView，只能做静态测试 + HTTP `/progress`/trace/像素复验；如需 GUI 点击验收需用户解锁设备。仓库红线：截图不算验收证据，用进程表/HTTP/trace/像素统计（同 seed MAE≤2/255 或 PSNR≥35 dB、换 prompt 明显不同、全黑/灰/单色判失败；本会话已把同 seed 复现修到逐字节一致）。
6. **文档/提交/清理**：更新 `README.md`（§3 提到第 55 行 8-step 过时，另检查 4-step 默认说明/测试数仍 311，勿超 6 KB、勿写本机路径/实测时间线）、report 性能/对照记录与 handover；清理 `artifacts/test-tmp`、`.pytest_cache`、实验中间物与保活进程；按 Conventional Commits v1.0.0 英文祈使句拆分提交（建议 `fix(fast-dit)` 去晕染/确定性/独立 compilation、`feat(lora)` 4-step 自托管/默认化/剔除 8-step、`perf(fast-dit)` 融合/预取/缓存、`docs(report)`；不要 `git add` 权重/safetensors/artifacts/report 外的 md 等；新测试 `tests/test_fast_dit_quant.py`、`tests/test_vae_tile_and_lora.py` 记得 add）。是否新建 release/push/tag 按旧交接 §6 先确认用户。

## 5. 常用命令（本轮新增/修正）

```powershell
cd C:\Yet\Playground\local-t2i
$env:Path = "C:\Program Files\Git\bin;C:\Program Files\Git\usr\bin;" + $env:Path
$env:TEMP = "C:\Yet\Playground\local-t2i\artifacts\test-tmp"; $env:TMP = $env:TEMP
python -X utf8 scripts\check.py
python -X utf8 -m pytest -q --basetemp="C:\Yet\Playground\local-t2i\artifacts\test-tmp\pytest" tests
```

- 保活：`python -X utf8 C:\Yet\Playground\.scratch\antigravity-5503bb52\start_light_wake.py`（先确认 detached adb.exe 进程是否还在；`Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'adb.exe' -and $_.CommandLine -like '*KEYCODE_MENU*' }` 可查/停）。
- 冷启部署/跑测（必须绝对路径 + workdir）：
  ```powershell
  python -X utf8 C:\Yet\Playground\.scratch\antigravity-5503bb52\deploy_start.py
  python -X utf8 C:\Yet\Playground\.scratch\antigravity-5503bb52\run_safe.py C:\Yet\Playground\local-t2i\artifacts\experiments\dsh_final_fhd_p2\request.json C:\Yet\Playground\local-t2i\artifacts\experiments\<run> tier=fhd aspect=9:16 width=1088 height=1920 steps=4 accel=turbo cfg=1.0 seed=42 timeout=600 external_wake=1
  ```
  （若正在保活循环用 `external_wake=1`；不要同时再开第二个 MENU 循环。）
- 构建：`powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-apk.ps1 -Debug`（PowerShell 写 Java 文件注意无 BOM/保持 CRLF；C++ 保持 CRLF；改完跑 check.py+pytest；`at2i_fast_dit.cpp` 手动 `-Wall` 编译检查可用 NDK clang 同 build 参数）。

# `local-t2i` 交接文档（2026-12-29 第二次交接会话收尾）

> 上一份交接文档已写入本文件前一版本（见 `git diff report/handover.md` 或前序会话记录；3.2.0 发布版交接在 `git show v3.2.0:report/handover.md`）。本文件记录本次接手续跑后的**最新、已核实的真实状态**。
>
> **一句话状态**：用户因日程问题主动要求写交接并终止本线程。Phase 1（UI）已提交 `2daf767`；Phase 2 全部改动**仍在未提交工作树**（未做任何新 commit）。主机离线检查当前已验证全绿：`python scripts/check.py` 全过、`pytest` **302 passed / 9 skipped（共收集 311 例）**。4-step LoRA 的 GitHub Releases 自托管 `assets-lora-v1` **已发布**并打入 APK。真机画质在 range16 + per-tile V + 文本独立 tile + V1 softmax 下保持干净无晕染；**FHD ≤300 s 尚未达成**（4-step 新鲜 TE 折算约 ~375 s）。设备已 `force-stop`、熄屏，安装的是本 v3 `-Debug` APK。

## 1. Git、Release 与设备现场

### Git
- 子仓库：`C:\Yet\Playground\local-t2i`（Playground 根目录本身不是 git 仓库）。`core.hooksPath` 已是 `hooks`（hook 内跑 `python scripts/check.py` 和 `python -m pytest -q tests`，走 git-bash，提交时保证 `python` 与 `bash` 在 PATH 中）。
- 分支 `main` 顶端：`2daf767 fix(ui): isolate generation progress, live timer, and accel presets`（比 `origin/main` 领先 1 个 commit，未 push）。
- 未提交工作树（与上一交接相同文件集合，内容已更新）：**15 个跟踪文件修改 + 2 个新增测试**：
  - 修改（15 个）：`README.md`、`models/models.manifest.json`、`report/handover.md`、`scripts/build-apk.ps1`、`scripts/fetch-models.ps1`、`src/apk/node/com/at2i/node/ModelStore.java`、`src/apk/node/com/at2i/node/PictureCheck.java`、`src/apk/node/com/at2i/node/vk/CompiledStore.java`、`src/apk/node/com/at2i/node/vk/Flux2VaeTile.java`、`src/apk/node/com/at2i/node/vk/VkPipeline.java`、`src/apk/node/jni/at2i_compiler_core.cpp`、`src/apk/node/jni/at2i_fast_dit.cpp`、`src/device/index.html`、`tests/test_manifest_rules.py`、`tests/test_vk_compiler.py`。
  - 新增（未跟踪）：`tests/test_fast_dit_quant.py`、`tests/test_vae_tile_and_lora.py`。**提交时别忘了 `git add` 这两个新测试文件**，否则仓库单测数量与口径对不上。

### 4-step LoRA 自托管（Q7 选项 A）——已完成大部分
- **GitHub Release 已创建并上传资产**：`https://github.com/RePinkert/local-t2i/releases/tag/assets-lora-v1`（tag `assets-lora-v1` 指向远端 `main`），资产 `moss_image_sft_4step_v2.0_rank1.safetensors`，`9,377,240` 字节，SHA-256 `766d7696ac7b5c17775c9a82a18b8469521c0da155d31728427faae2aec1fbf8`（与 manifest、用户 Downloads 原文件一致）。
- `models/models.manifest.json` 条目 id 为 `moss-image-sft-4step-v2-rank1`（文件名 `moss_image_sft_4step_v2.0_rank1.safetensors`，`bundle_in_apk: true`，`steps: 4`，`rank: 1`，`credit`/`source_url`/`license` 齐全）。
- `scripts/build-apk.ps1` 在构建期从 `models/loras/` 读本地文件并强制 SHA-256 校验后打进 `assets/loras/` 和 `assets/loras/bundled_loras.json`（本次每次构建均输出 `bundled lora: moss_image_sft_4step_v2.0_rank1.safetensors`）。若本地没有该文件则静默跳过打包（在干净机器克隆构建时不会自动下载——按 Q7 A 设计是本地有就打包；若要严格保证「打包版必带」，可改为本地缺失时先按 manifest URL 拉取并校验，注意不要破坏离线构建测试）。
- `ModelStore.extractBundledLoras()` 真机已验证自动释放到 `loras/`，`loraListJson()` 输出 `credit`/`steps` 等元数据。
- 三处 Credit 已在代码/文档中落实：`models/models.manifest.json`（`credit`）、`README.md`（BakaPotatoLord + akhaliq 链接）、应用内 LoRA 卡片（`ModelStore.loraListJson` 下发 `credit` 且 `index.html` 的 `loraCreditLabel` 对 `moss_image_sft_4step_v2.0_rank1` 返回 `BakaPotatoLord · Civitai #3077665 / akhaliq MOSS-Image-SFT-4-steps v2.0`）。
- **未完成**：按用户要求二选一**剔除较弱加速 LoRA**（见 §6）。

### 设备现场（REDMI K80 Ultra，`HYWGSOFQDU9HBY8T`，MT6991，16 GB RAM，Android 17）
- 当前安装：本工作树 v3 `-Debug` APK（构建于本次会话约 18:55，含 v3 C++、repack 跳过、打包 4-step LoRA），包名 `com.at2i.node`，未卸载、未清数据、未改系统设置、未 root、未重启手机。
- 已执行 `am force-stop com.at2i.node` 与 `KEYCODE_SLEEP` 熄屏；设备 `/data/local/tmp/` 下的探针二进制与 `zc_weights.bin` **已全部删除**（只剩 `dalvik-cache`）。主机无后台任务在跑。
- 交接时电池温度 **39.0 °C**（刚跑完 FHD），电量 100%，`MemAvailable` ~8.4 GB。**下次跑计时前务必先晾到 ≤35 °C**，否则 pass 会因热漂每步慢 3–5 s。
- `dit_w8.bin` 缓存（base 与 4-step 合并，格式 `AT2W8V02`）与 TE 缓存都在设备上；装机后首次 4-step 运行 `lora_merge_ms` 为毫秒级（缓存命中）。
- 设备 `loras/` 目录中目前同时存在 `moss_image_sft_4step_v2.0_rank1` 和旧 8-step `moss_accel_default`（设备上 `active_loras` 当前只激活 4-step）。设备时钟比主机慢约 1 小时（看 logcat 时间戳对齐时注意减 1 小时）。
- CPU 拓扑实测：cpu0–3 `cpuinfo_max_freq` 2.4 GHz（A720），cpu4–6 3.3 GHz（X4），cpu7 3.73 GHz（X925 prime）。`_SC_PHYS_PAGES` 算得物理内存 >10 GiB，故 `evict_layers = false`（不会对 mmap 的 `dit_w8.bin` 做 `MADV_DONTNEED`）。

## 2. 本次会话的代码改动（均未提交）

### 2.1 `src/apk/node/jni/at2i_fast_dit.cpp`（v3 版本，NDK `-Wall` 零警告编译通过）
- 当前源码快照备份在 `C:\Yet\Playground\.scratch\antigravity-5503bb52\at2i_fast_dit_v3_owner8.cpp`；V2 原始基线备份在同目录 `at2i_fast_dit_v2_base.cpp`（注意它是 15:51 的早期版本，不含 range16）。CRLF 行尾保持（2409 行 CRLF，无 BOM，无注释）。
- **数值方案保持上一会话验证过去晕染的配置**：`kQktOutRange = 16.0f`、`kPvOutRange = 3.0f`、V1 softmax（`rsc = std::max(1.0f, s * 0.25f)`、`lt_q = s`）、per-tile 独立 V scale（`v_sc_img`/`v_sc_txt`）、文本单独成 tile（`kt_txt` 64 对齐）、`ensureDit` 编译每并发槽独立 `comp` + `exec_fail_rc` 硬失败。真机 trace 中 `qkt_clip_pct = 0`、`pv_clip_pct = 0.000–0.004`、`nan = 0`。
- **删除了文件 fd 零拷贝权重路径**：`probe_zero_copy`、`FileFdOffset`、`FileFdDirect`、逐层 `memCreateFromFd`/`layer_mem` 全部移除，权重固定走 `shared_w` ashmem（`SharedShm`）。原因见 §4（17:55 版开启 `FileFdOffset` 后连续两次把 app HTTP 和 adbd 拖到长时间假死）。`summary` JSON 里保留 `"zc_mode":0` 兼容 trace 字段，删除了临时调试字段 `sm_cpu_ms/sm_tiles/sm_rows/w_copy_ms/w_copy_bytes`，也删了无用的 `kPvTargetSum`、`detect_attention_affinity_masks`/`affinity`。
- **跨 pass 统一 `S = hw + valid_text` 线性层**：删除了独立的 `fc_txt_*`（M=384）文本线性池与 `y_q_txt` 等缓冲区，图像与文本 token 一起按 `m_img` 分块做 RMSNorm 量化/FC/反量化（每行 scale 独立、int8 点积整数累加，数学上逐行等价）。当前 `m_img` 公式为 `n_lin_target = max(1, (S + 2175)/2176)`，`m_img = align128(ceil(S/n_lin_target))`（FHD P2 `S=8247` 和 P1 典型 `S≤8544` 都得到 `m_img=2176, n_lin_chunks=4`），纯线性流水线程数从 9（4×2+1 文本线程）降为 8。
- **跨 generation 复用 `FastDitCtx`**：`fast_dit_close` 把 ctx 移入静态 `g_spare_ctx`（保留 mmap、`fd`、已编译 NNAPI pool、shm、线程池 `pool` 与工作向量），`fast_dit_open` 按 `(st_ino, st_size, st_mtim.tv_sec, st_mtim.tv_nsec)` 匹配直接复用。Java 侧无需改（仍每次 run `nativeOpen`/`nativeClose`）。实测 `dit_load_ms` 3–6 ms，`lora_merge_ms` 3 ms。
- **`ThreadPool` 改为固定 worker id 派发**：不再在锁内给每个 worker 拷贝 `std::function`，`cur_fn` 在 `active_rem` 归零前不被改写（已审查无数据竞争）；`run_n(1)` 在调用线程直接跑。
- **softmax 内循环去水平 max 分支**：`vbslq_f32(vcgeq_f32(d, -16.0f), fast_exp_neg_neon(d), 0)` 掩码清零替代每 8 元素 `vmaxvq_f32` 分支（顺带让 SIMD 尾部与标量尾部的 `< -16` 清零语义一致，误差 ≤ exp(-16) 量级，对图像无可见影响，CPU softmax 总耗时实测下降 ~8%）。
- **注意力改成 8 lanes、固定 lane→NPU 线程归属（这是当前的性能回退点，见 §3/§5）**：`attn_w[8]`、`attn_slots[8]`，每条 lane 有自己的 `qkt/pv/qkt_txt/pv_txt` exec；`npu_q[4]` 每条 NPU 线程一个队列，lane `l` 只投递给 NPU 线程 `l % 4`。初衷是让每个 NPU 线程只碰少数 exec，但实测导致某线程的 2 条 lane 同时处于 CPU softmax 阶段时该 NPU 线程空转（无工作窃取），`attn_core` 反而从 42.4 s 涨到 **50–53 s**。

### 2.2 Java（`VkPipeline.java` / `CompiledStore.java`）
- `CompiledStore.ensureDitTier` 新增第 6 参 `boolean repackChunks` 重载（原 5 参委托 `true`）；`repackChunks=false` 时只保留 `needHeadUpgrade` 检查与必要 head 模板升级，不做 5 个 Vulkan DiT 分片 `.repack`、不改 `compiled_tier`。
- `VkPipeline` 把 `useFastDit` 提前到 repack 之前计算，调用 `ensureDitTier(..., cancel, !useFastDit)`：FastDiT 路径 `repack_ms` 从 **5200 ms 降到 1 ms**（且不再把 Vulkan 分片在 512/fhd 之间来回重打包）。非 FastDiT Vulkan 路径行为不变。
- 没有新增 Java lambda（避免 `LambdaMetafactory`），`Flux2VaeTile`/`PictureCheck` 的既有改动未回退（VAE `stride` 保持 **16**、`DEFAULT_OVERLAP_PX=128`、内存态 `PictureCheck.looksWrong(argb,w,h)`）。注意 **VAE stride 24 已实测 PSNR 29.7 dB，非视觉无损，勿改回 24**（除非有新口径的 PSNR ≥ 65 dB 证据并经用户认可）。

### 2.3 测试与 README（当前离线已全绿）
- `tests/test_fast_dit_quant.py`：改为断言 range16、`kPvTargetSum` 不存在、`rsc = std::max(1.0f, s * 0.25f);` 与 `lt_q = s;`、无 `fc_txt_3k`/`probe_zero_copy`/`FileFdOffset`/`FileFdDirect`、存在 `shared_w_3k`/`g_spare_ctx` 等；仿真 helper `_sim_fast_dit_attn` 与 C++ 口径一致（含 fp16 `tmp_f16` 舍入、V1 `rsc`、`lt_q=s`）；数值测试验证 sharp attention 精度（`rel < 0.03`、`cos > 0.999`、`pv_c == 0`）以及文本 `±23472` V 离群在独立文本 tile 下的隔离（对比 global V `rel > 0.5` 负面对照）和统一线性分块逐行量化等价性。**注意别再用全同方向 `q_diff` 那种 QKT 饱和 33% 或常数 V 使 PV 累加超出 `kPvOutRange=3.0` 的假合成分布去断言 V1 softmax**（前面踩过，那是合成输入超出 int8 PV 动态范围而非真机回归；真机 `qkt_clip_pct` 与 `pv_clip_pct` 都是 ~0）。
- `tests/test_vae_tile_and_lora.py`：VAE 断言改为 `DEFAULT_STRIDE_UNP=16`、`DEFAULT_OVERLAP_PX=128`、112 tiles、overlap 128 feather cache；`PictureCheck` RAM 重载、LoRA 打包/署名/manifest 校验测试均通过。
- `tests/test_manifest_rules.py`、`tests/test_vk_compiler.py` 仍含上一阶段新增断言（包括 `test_vk_compiler.py` line 139 仍锁 `DEFAULT_ACCEL_LORA = "moss_accel_default"`——若按用户要求剔除旧 8-step LoRA 需同步改这里及 `ModelStore`/`index.html`）。
- `README.md`：测试数写为 `311`（与收集数一致，`test_report_rules.py` 会核对 `（\d+ 例`），测试说明改为注明 numpy 仿真用例与 bash 脚本检查依赖（原「只依赖 Python 标准库」不准确，因为 `test_fast_dit_quant.py` 用 numpy）。
- 复跑命令（本次验证通过）：
  ```powershell
  cd C:\Yet\Playground\local-t2i
  $env:Path = "C:\Program Files\Git\bin;C:\Program Files\Git\usr\bin;" + $env:Path
  $env:TEMP = "C:\Yet\Playground\local-t2i\artifacts\test-tmp"; $env:TMP = $env:TEMP
  New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
  python scripts/check.py
  python -m pytest -q --basetemp="C:\Yet\Playground\local-t2i\artifacts\test-tmp\pytest" tests
  ```
  结果：`check.py` 六项全 OK；`pytest` **302 passed, 9 skipped in ~37 s**（311 collected，符合 README）。`test_payload.py` 的 shell 语法检查必须有 Git bash 在 PATH，否则红 1 项。跑完可删除 `artifacts/test-tmp`（本次已删）。

## 3. 本次真机实测数据与 bench

### 应用内端到端（4-step LoRA `moss_image_sft_4step_v2.0_rank1` 激活，`steps=4, accel=turbo, cfg=1.0, seed=42`，均为 `-Debug` + `SharedShm`）
| 运行目录（`artifacts/experiments/`） | 分辨率 / tier | 总耗时 | 分解与 pass 指标 |
| --- | --- | ---: | --- |
| `dsh_4step_fhd_p2_opt1`（上一会话，旧 12 slot 共享队列 + 文本独立线性池） | FHD `1088×1920` / `fhd` | 385,374 ms | TE 25,666 + DiT 318,063 + VAE 34,914；`pass_ms` 70.4/73.3/…，`linear_ms` ~21.5，`attn_core_ms` ~42.4，`elem_ms` ~5.3 |
| `v3_640_p2_sanity`（v3） | `640×640` / **`768`** | 79,942 ms | TE 23,979 + DiT 47,416 + VAE 7,024；`pass_ms` 11.4→8.8 s；图干净锐利无晕染（已目检），`pixel_healthy=true` |
| `v3_fhd_p2_r1`（v3） | FHD `1088×1920` / `fhd` | **348,251 ms（TE 缓存命中 `te_ms=0`！）** | DiT 317,330 + VAE 30,901；`repack=1 ms`、`lora_merge=3 ms`、`dit_load=3 ms`；4 步 `pass_ms` = 72.6 / 75.1 / 77.9 / 79.0 s，`linear_ms` = 18.7 / 20.2 / 20.8 / 21.4 s，`attn_core_ms` = 49.9 / 50.9 / 52.8 / 53.0 s，`elem_ms` = 3.1–3.5 s |

- `v3_fhd_p2_r1` 因 prompt 与刚才 640 跑相同命中了 TE 缓存（`teKey` 只含 prompt/quant/CFG 不含分辨率）；**折算新鲜 TE + 分词（~26.5 s）后约 ~375 s**，与 `opt1` 385 s 比只快了 ~10 s，主要省在 `repack`（−5.2 s）、`elem_ms`（−2 s）与部分线性，注意力固定归属路由把省下的 NPU exec 时间全吃掉了还倒亏。
- v3 注意力的好信号（`v3_fhd_p2_r1` trace）：NPU `execCompute` 线程时间和在下降——`attn_qkt_ms` 67.3–72.4 s、`attn_pv_ms` 79.2–84.1 s（合计 **146.6–156.5 s**，`opt1` 为 160.4–167.4 s）；CPU softmax  elapsed 总和 `attn_softmax_ms` 也从 201 s 降到 182–193 s。**即 v3 单算子/softmax 更快，只是 `npu_q[4]` 固定归属造成每 pass ~13–14 s 的 NPU 线程空闲（NPU 线程 `execCompute` 占用率只有 ~74%）**。改回共享队列让 4 个 NPU 线程自由抢任务即可同时吃到「exec 变快 + 高占用」。
- 非 pass 分解（FHD）：step1 `total_ms - pass_ms` ≈ **10.3 s**（首次 Vulkan `stemMod`/`headMod` shader 编译与 warmup，每 run 都重建模块故每次都付）；step2–4 的 `total_ms - pass_ms` 仅 **~0.65 s/step**（stem/head 推理本身很快）。VAE stride16 112 tiles 约 **31 s**。Te 新鲜约 **25 s** + 分词 ~1.5 s。
- 预算推算（新鲜 TE）：非 pass 固定成本 ≈ TE/分词 26.5 + VAE 31 + stem/head/step1 warmup ~12 + 其它 ~1 ≈ **70 s**；若把 stem/head 模块跨 run 缓存省掉 ~8 s step1 warmup，则固定成本 ≈ **~62 s**。要 ≤300 s，4 pass 平均需 **≤ ~59 s/pass**（留安全余量建议做到 **~52–55 s/pass**，对应总耗时 ~275–288 s）。

### 设备独立 NPU FC bench（4 NPU 线程并发，各线程重复 `execCompute` 取平均每轮墙钟；二进制源码当时放在 `artifacts/tmp`，已清理，可用 `.scratch` 下 `fcbench.cpp` 改 `cfgs` 重编）
- Linear `N=3072,K=3072`（int8）聚合吞吐随 `M` 非单调变化，深坑与甜点位都很明确：
  - `M=1024` 13.23 ms（2.92 TMAC/s）；`M=1664` 19.92 ms（3.15）；`M=2048` 23–26 ms（2.97–3.36）；**`M=2112` 38.63 ms（2.06 TMAC/s 深坑，禁用）**；`M=2176` 24.29 ms（3.38）；`M=2560` 26.19 ms（3.69）；`M=2816` 28.70 ms（3.70）/另一轮 30.09（3.53）；`M=3072` 30.56 ms（3.79 TMAC/s）。
- FFN UP `N=4096,K=3072`：`M=2048` ~3.10 TMAC/s（另一轮 2.74）、`M=2176` 2.85、`M=2560` **3.40 TMAC/s（较优）**、`M=2816` 3.28、`M=3072` 2.87。
- FFN DN `N=3072,K=4096`：`M=2048` ~3.08、`M=2560` 3.37、`M=3072` **4.72 TMAC/s（突出甜点位）**。
- Attention QKT `N=2752,K=128` 与 PV `N=128,K=2752`（`M` 为 query 维 `mq`）：
  - `M=2048`：QKT 4.52 ms（0.64 TMAC/s），PV 4.80 ms。
  - `M=2304`：QKT 5.27，PV 5.43。`M=2560`：QKT 5.56，PV 5.91。
  - `M=2816`：QKT 6.16–8.58 ms（不稳/偏差，不如 2880），PV 6.66–6.78 ms。
  - **`M=2880`：QKT 5.86 ms（0.69 TMAC/s 本轮最佳），PV 6.18 ms（0.66 TMAC/s）**；`M=3072`：QKT 6.39（0.68），PV 6.44（0.67 TMAC/s，PV 最佳）。
  - **`M=4160 / 4224` 灾难性慢**：QKT 40.3 / 27.0 ms（0.15 TMAC/s），PV 15.65 ms——**严禁把 `mq` 推到 2 个 q-chunk 的 ~4160**（大 M 的 attention FC 在 Neuron 上并发调度崩塌，与线性 M 规律完全不同）。
  - 文本小形状（`M=2816, K/N=128`）单次 QKT ~2.0 ms、PV ~1.5 ms（每次调用固定开销占比高，保留小 `kt_txt` 独立文本 tile 的开销主要来自调用次数而非 MAC）。
- 应用内注意力 NPU 纯计算下限估算（`mq≈2816–2880, kt_img≈2752–2880`）：按 bench 速率约 **26–28 s/pass**；叠加 CPU softmax/DDR 竞争后现实目标约 **33–38 s/pass**（v3 在 NPU 忙比 ~74% 时为 50 s，`opt1` 在 NPU 忙比 ~95% 时为 42.4 s）。

## 4. 稳定性与 ADB 血泪教训（务必先读，避免再卡 20 分钟）

1. **文件 fd 零拷贝权重（`FileFdOffset`/`FileFdDirect` 绑定 `dit_w8.bin` 文件 fd 给 NNAPI FC 权重）与整机假死高度相关**：
   - 17:55 APK 修好 `probe_zero_copy` 使其选中 `FileFdOffset`（logcat `zero-copy mode=FileFdOffset`）后，上一会话的 FHD 运行（约 17:55 启动）和本次会话 18:18 的 FHD 运行 `vk-1798582715170` **两次都在开跑后数秒内 app HTTP `/health` 全部超时，随后 `adbd` 新 shell/exec-out 请求全部超时、设备在 host 显示 `offline`**。
   - 进程本身不死（`State: S (sleeping)`，101 线程全 `S`，无 D-state，RSS 反而只有 3.3 GB），`TinyHttp`/`NodeService` server 不再监听 8082（`cat /proc/net/tcp` 查不到 `1F92`），`adbd` 主循环也卡死约 20 分钟，直到 host 18:41 左右 adbd 自重启（先变 `unauthorized`）。期间 EP0 USB 控制传输与 `SET_CONFIGURATION(0)/(1)` 都能通，但 bulk `CNXN` 无人应答；非管理员权限 `pnputil /restart-device` 拒绝访问。
   - 改成纯 `SharedShm` 的 v3 后，连跑 640（80 s）和 FHD（348 s）全程每 5 s HTTP 轮询**零超时、零掉线**，adb 也一直正常。因此**不要在未隔离验证前重新打开文件 fd 权重零拷贝**。
2. **`ADB_VENDOR_KEYS` 必须写显式 key 文件路径（`;` 分隔）**：
   - 可用值：`C:\Users\28174\.android\adbkey;C:\Yet\Playground\local-t2i\artifacts\adbhome\.android\adbkey.project;C:\Yet\Playground\local-t2i\artifacts\adbhome\.android\adbkey`。
   - `adb kill-server` 重启后若只把 `ADB_VENDOR_KEYS` 设为 `.android` 目录，设备会卡在 `unauthorized`（它不会自动加载目录里的 `adbkey.project` 非标准命名私钥）；换成上面三个文件路径后立刻 `device`。
   - 已写好安全封装 `C:\Yet\Playground\.scratch\antigravity-5503bb52\adb_safe.py`（内置正确 `ADB_VENDOR_KEYS`、`TEMP/TMP` 指向 `artifacts/tmp`、所有 `adb` 调用强制 `timeout`，超时由 Python 杀子进程不残留孤儿）。所有 host adb 操作请用它或 `scripts/adb.ps1`（注意 `scripts/adb.ps1` 把 `ADB_VENDOR_KEYS` 设为目录，adbd 重启后可能需手动补上面的文件路径环境变量）。
3. **运行期间绝对不要做的操作**：
   - 不要调用 `dev-phone.resolve_connection` 或 `run_req.py`（`resolve_connection` 每次都执行 `adb shell am start`，且跑完/出错时会跑 `adb shell logcat` 长命令；并行再来一次 `am start` 会卡住 binder/adbd）。本次 18:20 并发跑 `resolve_connection` 和 `logcat` 是压垮 adb 的直接诱因之一。
   - 不要在 app 状态不明时跑 `adb shell logcat -d`（pty 长输出容易卡）；需要 logcat 时用 `adb exec-out logcat -d -t N` 并带 8–10 s 硬超时、失败容忍（健康时 `exec-out logcat -d -t 4000` 只要 0.33 s；崩溃诊断也可用 `logcat -d -T "12-29 HH:MM:SS.000"` 按设备时间过滤）。
4. **`TinyHttp` / `NodeService` 的固有风险（建议后续顺手修掉）**：
   - `NodeService.onDestroy()` 会 `server.stop()` 关掉 `TinyHttp` socket，而进程可能还活着；HyperOS 下 `START_STICKY` 不一定马上重启 service → 磁盘上的 `dev_session.json` 仍是旧 `pid/port/token`，但 8082 根本无人监听。遇到 HTTP 超时，先用 `pidof` 对比 `dev_session.json` 的 `pid`，再用 `am force-stop com.at2i.node` + 一次 `am start -n com.at2i.node/.MainActivity` 干净拉起，等 5–8 s 后验证一次 `/health` 200，**不要反复 `am start` 或反复打 HTTP**。
   - `TinyHttp.accept()` 的 `catch (IOException error) { return; }` 会在任何一次 accept 异常（如瞬时 `EMFILE`）后**永久退出 accept 循环且不打日志**。建议改成非 socket 关闭类异常记录日志并短暂退避（如 100 ms）后继续监听（socket 已关闭才退出）。当前没在 Phase 2 改它是为避免范围膨胀，但它是「进程活着、8082 静默不监听」的潜在隐患。
   - `MainActivity` 没有 `FLAG_KEEP_SCREEN_ON`：长测中熄屏/后台切换与多次 `am start` 会触发 surface 重建。跑测前 `input keyevent KEYCODE_WAKEUP` 一次并单次 `am start` 即可；如需长测不熄屏，建议只在 `MainActivity` 生成期间给 window 加本地 `FLAG_KEEP_SCREEN_ON`（window flag，不改系统设置，不违反红线），用完清除。
5. **新的安全运行驱动**：`C:\Yet\Playground\.scratch\antigravity-5503bb52\run_safe.py`（本线会话新建，配合 `adb_safe.py`）：
   - 启动时检查 `dev_session.json` 的 `pid` 等于 `pidof`、做 `adb forward tcp:<port_fwd> tcp:<port>`，然后全程只走 HTTP（每 5 s `/health` + `/progress`，每 20 s 一次 `/telemetry`），实时写 `<out>/progress.log`；结束时保存 `output.png`、`trace.json`、`response.json`、`samples.json`、打印各 pass 分解，最后 best-effort `exec-out logcat`（10 s 超时容错）。
   - **已知坑**：job 若秒败，它仍会去抓 `/gallery` 第一张旧图写成 `output.png`——**判断运行是否成功必须看 `progress.log` 最后的 `summary {...}` 或 `trace.json` 的 `phases.dit_steps`**，别只看 `output.png` 存在。`tier` 容量限制：640×640 不能用 `tier=512`（`1984 > 1408` 报「目标分辨率超出档位容量」），用 `tier=768`；FHD 用 `tier=fhd`。想刷新 TE 计时，换 prompt 或确认 `summary.te_ms > 0`（同 prompt 会命中 `te_ms=0`）。
   - 设备上 `MossScheduler`/`VkPipeline` 对 `tier` 的 `sCap` 约束：`actualSeq = hw + 384 <= tierSeqCap(tier)`。

## 5. 下一步提速建议（按性价比排序，保持无晕染优先）

用户硬口径（已在原始 antigravity 线程核对原话）：
- **无晕染/无色溢画质优先于 300 秒**（Round 1 Q3 用户答「是」）。视觉无损运行时优化口径是 **PSNR ≥ 65 dB**（Q6 用户同意；因此 VAE stride 24 实测 PSNR 29.7 dB 不能用）。
- FHD `1088×1920` 三条测试 prompt 全部 ≤ 300 s（prompt 文件在 `artifacts/experiments/dsh_final_fhd_p1|p2|p3/request.json`；P1 是用户投诉的雪狼图 prompt，`valid_text` 接近 384，P2 `valid_text=87`——`v3` logcat 实测 `hw=8160 txt=87 mq=2816 kt_img=2752 kt_txt=128`）。P1 的 `mq` 约为 2880，比 P2 的 2816 略高，要三条都实测，不能只拿 P2 达标交差。
- 纯运行时与已批准 LoRA 范围；`CPU_ALLOWED = false` 红线不变（不静默回退 CPU）；模型底座权重/量化不改（W8 FastDiT 缓存是既有路线）。

建议路线：
1. **先修注意力调度回退（改动小、预期 −10~14 s/pass）**：把 `at2i_fast_dit.cpp` 的 `npu_q[4]/npu_mu[4]/npu_cv[4]` 改回**单一共享 `npu_q` + `npu_mu`/`npu_cv` 工作窃取**（4 个 NPU 线程都能取任意 lane 的 QKT/PV 任务），`kAttnLanes` 先试 **12**（可与 `opt1` 的 12 slot 直接对照，也可 A/B 10/8）；保留 v3 已验证的 per-lane `AttnWorker` exec 复用、统一线性、mask softmax 与 `SharedShm`。预期 NPU 线程 `execCompute` 占用率从 ~74% 回到 ≥94%，按 v3 NPU exec 线程时间 150 s/4 ≈ 37.5 s 估，`attn_core_ms` 有望落到 **~38–40 s/pass**（对比 v3 50–53 s）。注意跨线程并发跑不同 `AttnWorker` 的 exec 正是 `opt1` 已经验证能跑通的（`opt1` 42.4 s 就是这么跑出来的）。
2. **注意力形状微调（需 A/B）**：`mq`/`kt_img` 按 fcbench3 结果，`mq` 在 2880/3072 较优（2816 QKT 慢且不稳），`kt_img` 目前公式算出 2752（3 tile 覆盖 8160）；可试 `mq` 取整到 2880 或调整 `n_img_tiles`/`kt_img` 使 `kt_img` 也接近 2880（注意 `kt_img` 变大 padding key 变多，按 `q_valid×k_valid` 实际 MAC 核算，不能只看单次调用快）。**严禁 `mq` 上到 ~4160**。
3. **线性 v4（当前 18.7–21.4 s/pass，bench 纯 NPU 下限 ~11–13 s）**：
   - 给 `FcDoubleSlot` 加按 `(w_mem, w_off)` 的 exec 缓存（每 slot ≤8 项；`w_off` 在 `SharedShm` 下恒为 0，每 slot 实际只会碰到 2–6 个 `w_mem`）：`bind_weight` 命中就直接换 `exec[0]/exec[1]` 指针，不再 `free_execs()` + `execCreate`×2，执行中不再反复建 execution；`release()` 统一释放缓存里的全部 exec。注意保持 `si[b]`/`so[b]` 双缓冲共享绑定不变（不同 weight 的 exec 绑到同一对 `si/so` shm 是安全的，因为同一 slot 同一时刻只有一个 NPU job 在跑）。
   - 权重拷贝与 NPU 重叠（把 4.75 GB/pass 的 `SharedShm` memcpy 藏起来）：目前 `prepare_weights` 在每个 stage 的 `run_n` 之前同步 memcpy 进 `shared_w_*`，NPU 全程干等。方案：双槽（按层奇偶 `li&1`）+ 每 stage 独立 weight shm（避免同层 O 覆盖 QKV：如 `sw_qkv[2][3]`、`sw_o[2][1]`、`sw_up[2][4]`、`sw_dn[2][2]`，合计约 **226 MB** ashmem）+ 一个专用 `std::thread` 预取下一层（只用 `memcpy` 不调用 `pool.parallel_for`，避免重入线程池）。握手要点：主线程按 `w_stage_mask[s]` 等对应 stage 位就绪再跑 NPU；主线程整层用完 slot `s` 后把 `w_free_for[s] = li + 2` 通知预取线程复用；每 pass 开始 `reset_weight_prefetch()` 设置 `w_stop_pass` 并等预取线程空闲（`!w_busy`）后重置状态；`~FastDitCtx` 先置 `w_stop` 再 join。这样 weight memcpy 完全藏进约 1.5 s/层的 NPU 计算背后。
   - `m_img` 按 bench 甜点选但务必算 padding：FHD `S` 在 8247–8544，`m_img=2816` 时 `ceil(S/2816)=3`（`3×2816=8448` 覆盖 P2 `8247`，但对 `S>8448` 的 prompt 会变 4 块导致 `m_img` 重编 pool，且 `m_img=2816` 对 `S=8544` 是 `4×2816=11264` 大 padding——所以按 `n_lin_target` 动态算 `m_img` 会随 `S` 变）。更稳的做法是固定 `n_lin_chunks = ceil(S/2880)`（FHD 三条 prompt `S≤8544` 都是 **3 块**，`m_img` 固定 **2880** 或 **2816**：先 bench `lin/up/dn` 在 `M=2880` 的速度；若用 `m_img=2880`，3 块总 pad 行数 `8640-S` 只有 ~1–4%，且 3 个线性 worker 各 1 块、QKV 9 个 job 分给 4 worker 会有的多有的少——或选 `n_lin_chunks` 固定 4 且 `m_img` 在 2048 附近找 256 倍数：256 倍数里 2048 是 `8×256`、2304 是 `9×256` 未测线性，先补测 `lin/up/dn` 在 `M=2304`、`M=2816`（3 块方案）的真实吞吐再定）。注意 `m_img` 决定 `FcDoubleSlot` 的 `M` 编译形状，固定 `m_img` 才能让 `g_spare_ctx` 和 `ensure_pools` 跨 prompt/跨 run 复用线性 pool（`m_img` 变了会触发 12 个线性 NNAPI comp 重编，每次约 1–2 s）。
4. **固定开销（非 pass，约 62–70 s）**：
   - 跨 run 缓存 `stemMod`/`headMod`（`VkPipeline` 内按 `ckptId+quant` 缓存 `Module` 字段并复用，换模型时 `safeDestroy` 旧的；`nativeOpen` 同理已靠 `g_spare_ctx` 跨 run 复用）：可省掉每 run step1 的 ~8–10 s Vulkan shader 编译；也可在 TE 编码阶段并行预跑/预热 stem。注意 `stemMod`/`headMod` 在 `keepResident` false 时原来每次 run `loadVulkanModule`/`safeDestroy`，改缓存时确保异常路径与最终 `release` 不重复销毁。
   - TE：8 分片 Vulkan forward 共 ~25 s（分片 forward 各 ~2.9 s、首个 ~4.7 s），`load_ms`/`destroy_ms` 很小；同 prompt 有 `teCacheHit`。300 s 验收必须按新鲜 TE 算，别拿缓存命中的 `total_ms` 冒充。
   - VAE：stride 保持 16（112 tiles ~31 s）。可 A/B `VAE_WORKERS` 2→4（若 GPU 已饱和则无效甚至变慢；只有更快且与 stride16 基线 PSNR ≥ 65 dB 才保留）。
5. **降温与计时纪律**：每轮 FHD 对比前 `am force-stop`、熄屏晾到电池 ≤35 °C；核对 `trace.json` 的 `te_ms`（新鲜 TE 应 ~23–27 s；若遇到交接文档提过的 `te_ms≈161 s` 异常慢 TE 样本直接丢弃重跑）；同 seed 对比图。

## 6. 仍未完成的用户验收项与提交前清单

按用户原始要求逐条核对，当前完成度如下：

1. **3 条 prompt FHD `1088×1920` ≤300 s 且无可见色溢/晕染**：**未完成速度门**（当前新鲜 TE 折算 ~375 s）。去晕染本身已在 range16 + per-tile V + 文本独立 tile 方案下于 P1（8-step 5-of-8，`dsh_range16_fhd_p1`）和 P2（4-step，`dsh_4step_fhd_p2_opt1` 与 v3 640）目检干净；但 **4-step 下 P1/P3 的 FHD 图还没出过**。三条 prompt 的 `request.json` 在 `artifacts/experiments/dsh_final_fhd_p1`、`dsh_final_fhd_p2`、`dsh_final_fhd_p3`；V1 参考图 `dsh_aa_e_fhd_p2`、`dsh_a_640_s8`；用户投诉原图 `C:\Users\28174\.gemini\antigravity\brain\5503bb52-3eec-4219-bc65-37dbb8ec4d92\.user_uploaded\media_1798569917395_c0196c85.jpg`。达标后还要做样张各自画幅（`request.json` 里 `aspect`/`width`/`height`）与 FHD P1/P2/P3 三图无晕染验收。
2. **按实测二选一剔除较弱加速 LoRA（用户明确要求，不能两个都留）**：
   - 用户原话（Round 2 Q8）：「应该根据实际情况直接剔除一个，你在想什么？」指在 4-step rank-1 与 8-step `moss_accel_default` 之间按实际效果只留一个。
   - 已有事实：4-step rank-1 实跑 4 pass（无跳步缓存）FHD P2 ~385 s（旧 opt1）/~375 s（v3），画质好；8-step `moss_accel_default` 5-of-8 跳步缓存 FHD P1 曾 488.9 s（`dsh_range16_fhd_p1`）且历史上 5-of-8 被怀疑参与晕染/曾是零退化基线。**还缺同 prompt、同 seed、同量化、受控温度的 4-step vs 8-step（8-of-8 或 5-of-8）640/FHD 画质速度对照与明确淘汰记录**，做到「根据实际情况」剔除有据可查。
   - 若剔除旧 8-step（若实测 4-step 胜出）需改：
     - `ModelStore.DEFAULT_ACCEL_LORA`（当前 `"moss_accel_default"`，控制未配置用户默认激活的 LoRA）与默认 `steps` 映射；`ModelStore.activeLoras()` 默认分支；`tests/test_vk_compiler.py` line 139 的字符串断言（以及检查其它测试是否引用 `moss_accel_default`）。
     - `index.html` 的 `loraDisplayName`（`moss_accel_default` 显示为「MOSS 加速 LoRA（默认）」）、`isAccelLoraName`/`recommendedStepsForAccel`/`applyAccelPreset` 的默认联动（4-step 时 `turbo` → 4 步）。注意 `test_design_rules.py` / `test_ui_selection.py` 对 `index.html` 有严格约束（如禁止字面 `steps: 4` 等，改前先读这两个测试）。
     - `models.manifest.json` 目前只有 4-step 条目（没有 `moss_accel_default` 条目）；`scripts/fetch-models.ps1` 若仍会把旧 8-step 拉下来要一并处理。
     - 设备上的落选 LoRA：仓库有产品内接口 `POST /loras/delete`（`NodeServer.deleteLora`——用前先读 `NodeServer.java` 中该方法实现确认参数与行为），或在应用 UI 里删除。不要卸载 APK、不要清应用数据（红线）。
3. **两级门控（Q9 用户答「3.二级」）**：用户指定两级门控并加一档「画质与速度」档位（Phase 1 已加 `hybrid` 分段精修档并做步数/LoRA 联动）。`VkPipeline.isStepCfg` 已有 `hybrid` 逻辑（`hybridLimit = (numSteps+2)/3` 前几步 CFG），需检查其 `needNeg`/`cfg` 值是否真按 Civitai 38059 思路「前段强引导锚定色彩、后段加速收尾」工作，并在实测若第一级 4-step 已干净无 Turbo 色灰，记录结论；若需演示/验收 `hybrid` 档 UI 联动，在最终 APK 上跑一遍确认无意外弹窗、计时器走秒、`hybrid` 不超时爆内存（`needNeg` 为真时 DiT pass 数会变多，FHD 总时长会超 300 s——300 s 验收针对 turbo/4-step 路径，`hybrid` 作为画质备选档）。
4. **GitHub 自托管剩余检查**：`assets-lora-v1` 已发布（已完成）；确认 `scripts/fetch-models.ps1 -Id moss-image-sft-4step-v2-rank1` 能从该 URL 正常下载并过 SHA-256/size 校验（脚本已修 `Get-EntryDir` 支持 `role=lora` 落 `models/loras/`，但还没实测远端 URL 下载流程，建议在断网/移走本地缓存的临时目录策略下或先改 `-Id` 测一次再恢复本地文件）。`build-apk.ps1` 本地无 safetensors 时目前跳过打包——决定是否强制构建期下载（见 §1）。
5. **UI 最终真机复验**：Phase 1 UI（`2daf767`）此前已验收通过（无 `#setupCard` 误弹、实时秒表/进度/ETA、`正在渲染` 行显示激活组件 `active_component`、4 档预设联动含 `hybrid`）。本次只改了 `VkPipeline`/`CompiledStore` 的 repack 参数与 C++，理论上不动进度字段，但最终 APK 上仍须按验收口径用**进程表/HTTP `/progress`/trace/像素统计**复验一次（仓库红线：截图不算验收证据，像素判据全黑/全灰/单色判失败、换 prompt 图必须明显不同）。
6. **测试与文档、清理、提交**：
   - 当前 `check.py` + `pytest`（302 passed / 9 skipped）已绿；后续每次改 C++/Java/测试后重跑 `check.py` 与 `pytest`（README 的 `311` 若增删测试同步改，否则 `test_report_rules.py` 会红）。
   - `README.md` 遵守根级硬规则（≤6 KB、不写本机绝对路径/设备私有事实/逐轮实测时间线/历史事故表，那些放 `report/`）；`AGENTS.md` ≤4 KB 不用动（无新可迁移红线需要写进去）。实测性能数据写 `report/` 下报告（例如更新 `report/spike.md` 或新建脚本产物式报告文件按仓库惯例——注意根规则说每项目只有 README+AGENTS，`report/` 为交付产物例外，跟现有 `report/release-*.md`、`report/handover.md` 一致）。
   - 清理：`artifacts/tmp`、`artifacts/test-tmp`、`.pytest_cache` 等；设备探针本次已清空，后续若再放探针验收完清理 `/data/local/tmp`。`models/` 下权重不入库（`.safetensors` 不许 `git add`），`tools/`、`artifacts/` 不入库。
   - 提交按 Conventional Commits v1.0.0（英文祈使句、首词小写、句尾无句号、≤72 字符，一个 commit 一件事），建议拆分：
     - `fix(fast-dit): ...`（NNAPI 独立 compilation 修 HAL 并发崩溃 + exec 硬失败 + range16/softmax/V tile 去晕染数值修复 + 单测；注意当前工作树已叠上 v3 改动，提交前若先做 v4 提速并验收，就按逻辑归属拆成 fix/perf 两个 commit 或合理合并说明动机）
     - `feat(lora): ...`（4-step rank-1 manifest/自托管打包/提取/Credit 与 `PictureCheck` RAM 检查、`Flux2VaeTile` 封装等）
     - `perf(fast-dit): ...` / `perf(dit): ...`（repack 跳过、统一线性、池复用与实测有效调度）
     - `docs(report): ...`（report 记录与 handover；`README` 更新随对应改动或 docs 提交按仓库惯例）
   - 发布新版（如用户继续要求发布 release）：参照 `v3.2.0` 流程——非 debug `build-apk.ps1`（带 `-Debug` 以外默认 release），输出到 `artifacts/release/`，生成 `SHA256SUMS.txt` 与 `report/release-<ver>.md`，确认 APK v2/v3 签名、非 debug 真机测一遍（注意非 debug 无 `run-as`，`dev-phone.py` 走 USB 依赖 debug `run-as`，需走 LAN/`--token` 或前台 UI）、再发 GitHub Release 并 push `main`/tag（push 前确认用户意图）。

## 7. 常用命令速查

- 安全 adb 封装：`C:\Yet\Playground\.scratch\antigravity-5503bb52\adb_safe.py`（`from adb_safe import adb, session`）。同目录 `adb_safe.py` 与 `run_safe.py` 都不在仓库内，不会触发仓库 lint。
- 构建 `-Debug` APK：`powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-apk.ps1 -Debug`（产物 `artifacts\at2i.apk`）。安装用带 `timeout` 的 Python `adb(["install", "-r", "-g", str(apk)])`（不要用 `install-apk.ps1` 相对路径或裸 PowerShell `& adb` 无超时调用）。**PowerShell 5 的 `Set-Content -Encoding UTF8` 会写 BOM 导致 javac 失败；写 Java 用 `[System.IO.File]::WriteAllText(..., UTF8Encoding($false))` 或 Python 二进制写；`at2i_fast_dit.cpp` 保持 CRLF。**
- 冷启动 app 并验证 server：`am force-stop com.at2i.node` → `input keyevent KEYCODE_WAKEUP` → 一次 `am start -n com.at2i.node/.MainActivity` → 等 ~8 s → 调 `run_safe.connect_local()`（断言 `session.pid == pidof`）→ `/health` 200。看 `active_loras` 确认只有 4-step 激活（如需切回 8-step 做对照，用 `/loras/toggle` 在**非生成期间**切换并等 W8 缓存编译完成——可参考 `.scratch/antigravity-5503bb52/toggle.py` 的 HTTP 逻辑但不要照搬其中带 `resolve_connection` 的包装部分）。
- 安全跑 FHD P2 示例（在 `local-t2i` 目录下运行）：
  ```powershell
  python -X utf8 C:\Yet\Playground\.scratch\antigravity-5503bb52\run_safe.py artifacts\experiments\dsh_final_fhd_p2\request.json artifacts\experiments\<run_name> tier=fhd aspect=9:16 width=1088 height=1920 steps=4 accel=turbo cfg=1.0 seed=42 timeout=900
  ```
  P1/P3 把 `request.json` 换成对应目录即可（显式传 `width`/`height`/`tier` 覆盖，或先检查 `request.json` 自带的宽高 aspect）。
- 独立 NPU FC bench 重编方法：`C:\Yet\Playground\.scratch\antigravity-5503bb52\fcbench.cpp` 改 `cfgs` 数组，用 `tools\apk\ndk\android-ndk-r29\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android28-clang++.cmd -O3 -std=c++17 <src> -o <out> -ldl` 编译，再 `adb push` 到 `/data/local/tmp` 后 `chmod 755`、用 `adb exec-out /data/local/tmp/<bin> 4`（带 timeout）运行；测完删掉二进制。注意跑 bench 时确保 app 没有正在生成，且每次测前留意 NPU 热状态。
