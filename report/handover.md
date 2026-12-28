# `local-t2i` 交接文档（2026-12-28，DSH 接手轮）

> 状态：**FHD 画质已验证；≤300 s 未达成**。3 条 prompt 的 FHD 验收 `total_ms` 为 441–518 s，画质均合格。本轮因 K/V 池化实验画质回退触发用户设定的停止规则，已停在可回退状态。
> 本地 commit：`b32387e`（Phase 1 画质修复）、`8f2ab58`（Step 2.1 线程池 + 8 slot attention）、`188b1ce`（本文件）、`8f2ece7` 与回退 `53066e7`（softmax 线程数实验）。未 tag、未 push。
> 手机安装的 APK = `8f2ab58` 构建，出图与 Phase 1 逐像素一致。

## 1. 目标与约束（沿用上一轮，用户已确认）

- 真机 REDMI K80 Ultra（MT6991，序列号 `HYWGSOFQDU9HBY8T`）上，`C:\Users\28174\Downloads\prompt.txt` 的 3 条 prompt 直出 `1088×1920` FHD，`steps=8`、`cfg=1.0`、`seed=42`、`moss_accel_default` ON，`trace.json` 的 `total_ms ≤ 300000`，目检无显著美学损失。
- 本轮用户补充：开启加速 LoRA 且无显著美学损失的前提下允许减计算量手段（4-of-8 步缓存、块稀疏 attention、末段 attention 复用）；预算 2 小时；连续 2 轮进展 <5% 或任何画质回退立即停下汇报；允许本地 commit（不 tag、不 push）；范围为速度 + 3 prompt 验收。
- 红线：零注释、`vk/*.java` 禁 Lambda、`CPU_ALLOWED=false`、禁超分、保留步数预设、不 root/不重启/不卸载/不清数据、不 push。
- 用户 2026-12-28 追加：测试出图出现显著画质劣化的手段一律否决；当前只接受与 Phase 1 出图一致的结果。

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
| 4-of-8（复用 si=1,3,5,7） | 172,624 | 快 15%；与基线 MAE 14.07 / PSNR 19.35 dB，**用户判定为显著画质劣化，已否决** |
| 4-of-8 + K/V 2× 池化 | 150,347 | attention 11.4 → 6.7 s/pass，但**面部糊化，判为显著美学损失，已回退** |
| softmax 线程 6 → 4 | 191,871 | 640 快 5.6%、出图逐像素一致；FHD 494,861 ms 对 485,588 ms 无收益，已回退（`8f2ece7` / `53066e7`） |

- 4-of-8 只需改 `VkPipeline.java` 一行（`(si == 1 || si == 3 || si == 5 || si == 7)`）；FHD 外推约 404 s。用户判定其 640 出图为显著画质劣化，不得作为提速手段。
- 池化代码已从工作树移除。思路是 K/V 相邻图像 token 两两平均（键数 `hw/2 + text`），`n_tiles` / `kt` 按池化后长度重算。
- softmax 线程数实验：`kCpuAttnThreads` 6 → 4（commit `8f2ece7`），FHD 复测无收益后由 `53066e7` 回退。证据：`artifacts\experiments\dsh_c_640_s8`、`dsh_c_fhd_p2`。
- 证据：`artifacts\experiments\dsh_*`。

## 5. 下一轮建议（按优先级）

1. softmax 提速是唯一零损的 attention 杠杆：改 FP16 NEON exp、合并三遍遍历，目标线程累计 125 s → 60 s 以内；线程数保持 6。
2. TE 两个 chunk 并行（预计 −10 s）；VAE worker 3–4（预计 −5–10 s）。
3. 1–2 落地后估算：5 × (23 + 35 + 4) + 14 + 20 ≈ 324 s。步缓存保持 5-of-8，4-of-8 已被用户否决。
4. 若必须 ≤300 s，只能换计算路径（例如把部分 attention 卸载到 Vulkan compute），或重新讨论画质边界。
5. 仍未实测：LoRA 主动自编译（`scheduleW8CompileIfNeeded`）、LoRA OFF 与 384 回归。

## 6. 设备与环境

- ADB：`tools\platform-tools\adb.exe`；每次调用前设 `$env:ADB_VENDOR_KEYS = "C:\Users\28174\.android\adbkey;c:\Yet\Playground\local-t2i\artifacts\adbhome\.android\adbkey.project"`。
- 长测前 `svc power stayon usb; input keyevent KEYCODE_WAKEUP`。计时受机身温度影响明显（640 在 41 °C 起跑比 31 °C 起跑每 pass 慢约 4 s），建议起跑前 < 38 °C。
- 手机缓存保留：`dit_w8.bin`（4.76 GB）+ sig、LoRA、VAE pte、各 tier 块。
- 本轮收尾（2026-12-28）：已删除 `/data/local/tmp/goal_bench`、`stay_on_while_plugged_in=0`、`adb forward --remove-all`、`adb kill-server`；手机编译缓存保留，App 保持安装（`8f2ab58` 构建）。
- 测试脚本：`artifacts\tmp\final_accept.ps1`（三 prompt 串行 + 降温）、`artifacts\tmp\collect_latest.py`、`artifacts\tmp\app_query.py`；上一线程的 `phone_job.py` 在 `C:\Users\28174\.gemini\antigravity\brain\5bbfed20-f695-48df-8df3-44fe57b477aa\scratch\goal_fhd_v2`。
