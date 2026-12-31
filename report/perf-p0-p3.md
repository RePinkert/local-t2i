# FastDiT + Vulkan 后端优化实测报告（P0–P3）

- 基线提交：`5728117`
- 优化提交：`5a22d88`（P0 FastDiT C++）、`faff0bf`（P1–P3 Vulkan/JNI 管线与单测）
- 设备：REDMI K80 Ultra（`MT6991`，16 GB RAM，Android 17），4-step rank-1 LoRA，P2 提示词（`seed=42`）
- 门禁：`python scripts/check.py` 全绿（140 files, 0 comments）；`python -m pytest -q tests` **452 passed, 9 skipped**（461 collected）；Debug APK **65.5 MB**（`< 100 MiB`，`.so` DEFLATE 压缩 + 16 KB 对齐）

## 1. 优化项汇总

| 优先级 | 优化内容 | 涉及文件 | 实测验证结果 |
| --- | --- | --- | --- |
| P0 | 单一 `npu_cv` 消除漏唤醒 + `4l2b` 核群亲和（`kCpuAttnThreads=6`）+ 大小核隔离 `up+SiTU` + **CFG/分段 NNAPI 池跨 pass 复用**（`cur_m_img`/`cur_kt_txt`/`cur_mq`） | `src/apk/node/jni/at2i_fast_dit.cpp` | 1K 与基线逐字节一致（`sha16=89e56c25635f3bba`, `MAE=0.0`）；`lin_up` 在 38°C 下由 `5.25s` 降至 `5.01s`；2K CFG/分段 Step 1C/1U/2C 三次 pass **`pools_ms = 0`**（消除每 pass ~4s 重复编译） |
| P1 | 重新启用新鲜 TE 期间异步 `startFastDitPrepare`（修正 staged 变体路径与 `max(posValid, negValid)` 预编译）；`tensorStats` 仅在 `trace=true` 运行并改为 `float[8192]` 批量读；VAE 改为双常驻 worker + 复用输入缓冲 + 严格顺序累加 + 跨次模块缓存（保持 `stride=16` 无损） | `src/apk/node/com/at2i/node/vk/VkPipeline.java` | 1K 冷启 / 2K 分段 / 512 新鲜 TE 的 Step 1 **`pools_ms = 0`**；2K 150 块 VAE 解码仅 **`37.68s`（`0.251s/tile`）**；512 9 块 VAE 仅 **`2.53s`**；512 高温 43.6°C 新鲜 TE 总耗时 **`71.95s`**（优于低温基线 `75.59s`） |
| P2 | JNI 新增 `nativeAllocDirect`/`nativeFreeDirect` 将 `xBufC`（135 MB）迁至 native heap；`videoBuf`（130.5 MB）改为 `xMemC.prefixSlice` 零拷贝切片（同时消除每 pass 130 MB 拷贝）；FastDiT 下取消 `xBufU`（135 MB），cond/uncond 串行复用 `xBufC` | `at2i_fast_dit_jni.cpp`, `NativeFastDit.java`, `VkPipeline.java` | **2K 分段（`1328×2048`, `base_steps=1, tail_steps=1, base_cfg=2.5, tail_cfg=1.0`）零 OOM 跑通**（原基线在 TE 结束必现 `130,547,731 B` Java Heap OOM）；峰值剩余内存 **3.47 GB**（`vm_hwm=7.71 GB`），`w8_switch_ms=164 ms`，输出 3.35 MB PNG、`pixel_healthy=true` |
| P3 | 新增 `computeEtaStepMs` 剥离 Step 1 `pools_ms` 并限制冷启 `stem`/`head` 编译尖峰，第 2 步起重置为纯热步均时，同时校准 `estVaeSec`（`0.45 → 0.30 s/tile`） | `src/apk/node/com/at2i/node/vk/VkPipeline.java` | 512 同步池编译 `4.94s` 场景下，Step 2 起上报 `eta=30/25/20/15/10/5s`，与真实剩余时间 `30.5/25.4/20.3/15.2/10.2/5.0s` 误差 **≤ 0.5 s** |

## 2. 真机受控实测与画质验收记录

| 实验目录 | 配置 | 温度 / 状态 | 关键分项耗时 | 画质与契约指标 |
| --- | --- | --- | --- | --- |
| `opt_base_1k_cold`（基线 `5728117`） | `768×1360` 4 步 turbo，冷启新鲜 TE | 28.2→31.5°C（前台） | `total=164.6s`（TE `24.9s`、DiT `123.1s`、VAE `15.1s`）；`pass=28.0–28.3s`；`pools=3.57s`；`vm_hwm=8.35 GB` | `sha16=89e56c25635f3bba`，`qkt_clip=0`，`pv_clip≤0.001`，`nan=0` |
| `opt_base_fhd_cold`（基线 `5728117`） | `1088×1920` 4 步 turbo，冷启新鲜 TE | 35.8→40.1°C（前台） | `total=413.5s`（TE `24.7s`、DiT `352.5s`、VAE `34.7s`）；`pass=80.8–87.7s`；`pools=3.68s` | `sha16=291832a6a5f27ab2`，`qkt_clip=0`，`nan=0` |
| `opt_p0v3_1k_cold`（P0 A/B） | `768×1360` 4 步 turbo，大小核 `up+SiTU` | 38.2°C（前台） | `pass=27.81s`，`lin=10.60s`（`lin_up=5.01s`），`attn=16.36s` | 与基线逐字节一致（`MAE=0.0`，`sha16=89e56c25635f3bba`） |
| `opt_fg_fhd_cold`（P0–P3 合并，前台 Step 1） | `1088×1920` 4 步 turbo，冷启新鲜 TE | 34.4°C（Step 1 前台；Step 2–4 切后台至 41.5°C） | TE `24.5s`、**Step 1 `total=82.35s`（基线 `89.80s`，−7.45s）**、**`pools_ms=0`**、`pass=77.05s`（基线 `80.82s`）、`attn=56.15s`（基线 `59.70s`；`pv` `121.4→112.2s`、`sm` `176.3→160.8s`）、`vm_hwm=7.19 GB`（**−1.28 GB**） | **与 FHD 基线逐字节一致（`MAE=0.0`，`PSNR=∞`，`sha16=291832a6a5f27ab2`）**，`qkt_clip=0`，`pv_clip≤0.001`，`nan=0` |
| `opt_all_1k_cold`（P0–P3 合并） | `768×1360` 4 步 turbo，冷启新鲜 TE | 36.4→40.7°C（后台受限） | TE `24.0s`、**Step 1 `pools_ms=0`**、`dit_load=7 ms`、`vm_hwm=7.35 GB`（−1.0 GB） | 与基线逐字节一致（`MAE=0.0`，`PSNR=∞`，`sha16=89e56c25635f3bba`） |
| `opt_all_2k_staged`（P0–P3 合并） | `1328×2048` 2K 分段（`base=1 cfg=2.5` + `tail=1 cfg=1.0`） | 41.2→42.9°C（后台） | TE `50.6s`、**1C/1U/2C `pools_ms=0`**、`w8_switch=164 ms`、**2K VAE 150 块 `37.68s`（`0.251s/tile`）**、`min_mem_avail=3.47 GB` | **零 OOM**，`pixel_healthy=true`，`nan=0`，`qkt_clip=0`，PNG `3.35 MB` |
| `opt_all_512_p2`（P0–P3 合并） | `512×512` 4 步 turbo（TE 命中，同步池切换） | 43.0→43.2°C | `total=50.6s`（Step 1 含 `pools=4.94s`、VAE 9 块 `2.56s`）；Step 2 起 ETA `30/25/20/15/10/5s` vs 实际 `30.5/25.4/20.3/15.2/10.2/5.0s` | `pixel_healthy=true`，`nan=0`，`qkt_clip=0` |
| `opt_all_512_sunflower`（换提示词） | `512×512` 4 步 turbo，向日葵新提示词，新鲜 TE | 43.2→43.6°C | `total=71.95s`（TE `28.3s`、**Step 1 `pools_ms=0`**、VAE `2.53s`） | 与 P2 对比 `MAE=101.88/255`（`PSNR=6.73 dB`），`pixel_healthy=true` |
| 取消契约复验 | `768×1360` 去噪中途 `POST /cancel` | — | **`0.58s`** 内停止 NPU 并回到 `idle / 已取消生成` | 通过 |

## 3. 关键排除的负优化（经真机微基准与 A/B 证伪）

1. **`softmax_tile_to_u8` 预存 `raw_buf` 或 4 累加器 `vsum`**：虽可减少 ~21% softmax CPU 时间，但会破坏 ARM64 Clang `-O3` 下 `(sp*kp) - mx` 的 FMA 收缩（1 ULP 差异经 42 层放大导致 MAE 11–20/255），已舍弃以维持 `MAE = 0.0`。
2. **`softmax_tile_to_u8` 16 块阈值分支剪枝（`sm_skip`）与 `4l0b`（4 CPU 全在小核）**：在合成高稀疏微基准上可达 2.0–3.5x，但真实扩散注意力分布下未跳过块比例高、分支预测失效叠加小核降速，反而增加 ~3s softmax 耗时；已回退为无分支掩码 + `4l2b`。
3. **`setpriority(-10/+12)` 与 `weight_thread`/`QKV`/`O`/`DN` 亲和绑定**：`setpriority` 触发 HyperOS 功耗限频（峰值由 4179 mW 降至 2995 mW，1K `attn_core` 慢 +3.3s）；给线性全阶段加亲和频繁迁移线程导致 `lin` 由 `10.60s` 退化至 `11.36s`；仅保留 `AttnCore`（`4l2b`）与 `up+SiTU` 的大小核隔离。
4. **FHD 前台满速说明**：`opt_fg_fhd_cold` 的 Step 1 在 34.4°C 前台干净完成，与 `opt_base_fhd_cold` 同冷启条件相比 Step 1 直接缩短 **7.45s**（`89.80s → 82.35s`、`pools_ms 3.68s → 0`、`attn_core 59.70s → 56.15s`、`vm_hwm 8.47 → 7.19 GB`）且整图与基线 **逐字节一致**（`sha16=291832a6a5f27ab2`, `MAE=0.0`）；Step 2 起（`t=155s`）因手机切至其他前台应用进入后台限速（`avail` 骤降 1.3 GB、`sm` 由 `160.8s` 翻倍至 `326.2s`），故整图 4 步总耗时未取该次后台值，仅记录有效的前台 Step 1 对照与整图逐像素一致验证。
