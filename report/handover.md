# `local-t2i` 交接文档（3.3.0 发布版）

updated: 2026-12-31
owner: release
status: 3.3.0 已构建并发布，tag `v3.3.0` 指向发布提交；`main` 与 tag 已推送；工作树干净。设备已安装 release APK 3.3.0（versionCode 19），模型与数据缓存保留。FHD 300 s 目标仍未达成，当前最佳零可见退化结果为 FHD Prompt #2 `346.1 s`（复跑 `346.8 s`），距目标约 46 s。
next: 继续压缩 FHD 去噪耗时并补齐三条 prompt 与样张画幅的 FHD 验收；如需要与 3.2.0 逐像素等价，需要重新评估 FP16 Softmax 路径。
traps: FP16 Softmax 输出与 3.2.0 FP32 路径存在数值差异且非同像素等价；2K 仅验证分段 `base_steps=1, tail_steps=1` 路径；`CPU_ALLOWED = false`，禁止回退 CPU。
decisions: 默认加速 LoRA 切换为内置 4 步 rank-1 LoRA；保留 8 步 turbo 的 5-of-8 缓存；FP16 Softmax 仅影响数值舍入，重复运行与重复构建输出一致。
verify: `python scripts/check.py` 与 `python -m pytest -q tests`。

## 1. 本次发布

- 版本：`3.3.0`（versionCode `19`，minSdk `28`，targetSdk `35`）。
- 发布说明：`report/release-3.3.0.md`；校验和：`report/SHA256SUMS.txt`。
- APK：`artifacts/release/at2i-3.3.0.apk`，大小 `68,653,581` 字节，非 debug 构建，签名校验通过（v3，1 signer）。
- SHA-256：`e4252b36e268e47c15d2871a92090c95c64600b5b7095515476c101a3b80b954`。
- GitHub Release：`https://github.com/RePinkert/local-t2i/releases/tag/v3.3.0`，附 `at2i-3.3.0.apk` 与 `SHA256SUMS.txt`。

### 3.3.0 主要内容

- 默认加速 LoRA 切换为内置 4 步 rank-1 LoRA（`moss_image_sft_4step_v2.0_rank1`），构建期校验并打包，首次启动释放；不再默认使用旧 8 步加速 LoRA。
- Fast DiT attention 使用 ARMv8.2 FP16 NEON 8-lane softmax（FP32 求和与异常范围回退），4 个 NPU 线程独占大核、4 个 CPU softmax 线程独占小核，`up+SiTU` 大小核隔离；取消请求立即中止 NNAPI 计算。
- 2K 分段内存修复：Fast DiT 序列缓冲迁到 native heap，`videoBuf` 零拷贝切片，cond/uncond 串行复用缓冲；2K 分段零 OOM 跑通。
- 新鲜 TE 期间异步预编译 W8 池（`pools_ms=0`）；VAE 双常驻 worker、输入缓冲复用与跨次模块缓存（保持 `stride=16`）；Step 1 ETA 剥离池编译尖峰，Step 2 起误差 ≤ 0.5 s。
- 工作台重构：画布 + 底部抽屉 + 进度条 + 瀑布流画廊、灯箱完整提示词/复制/复现/删除、离线动画库；随机 seed、画廊 sidecar 元数据与收藏、删除、显式保存系统相册、通过缓存目录 ContentProvider 分享。
- 设备存储查看与回收：清理冗余 W8 缓存与未使用 Vulkan DiT 分片，保护原始 DiT 权重。
- 其他修复：分批抽卡上限 4 张、远程节点连接前校验、自定义 CFG 模式自动分段避免 4 步 LoRA 双重 CFG、返回手势拦截、参数下拉锚定与弹层对比度调整。

## 2. 已实测结果

设备：`25060RK16C` · SoC `MT6991` · NNAPI Fast DiT（`nnapi_fast_dit`，`w4a8_g128`）· MOSS-Image · 4 步 rank-1 LoRA · `steps=4`、`cfg=1.0`、`seed=42`、`accel=turbo`。基线为优化前提交 `5728117`。

| 场景 | 基线 | 3.3.0 | 关键分项 |
| --- | ---: | ---: | --- |
| 1K `768×1360`，冷启新鲜 TE | 164.6 s | **143.2 s**（−13%） | TE 24.3 s、DiT 103.2 s、VAE 14.2 s；pass 24.1–24.4 s；`attn_core` 12.2–12.6 s；softmax 16.6–17.7 s；`pools_ms=0` |
| FHD `1088×1920`，冷启新鲜 TE | 413.5 s | **346.1 s**（复跑 346.8 s，−16.3%） | TE 24.9 s、DiT 286.3 s、VAE 33.4 s；Step 1 `attn_core` 43.4 s、softmax 71.4 s、NPU 利用率 97.8%；`pools_ms=0` |
| 2K 分段 `1328×2048`，`base_steps=1, tail_steps=1, base_cfg=2.5, tail_cfg=1.0` | 基线 TE 结束 OOM | **零 OOM**，总耗时 698.4 s | TE 50.6 s、峰值剩余内存 3.47 GB、`w8_switch_ms=164 ms`、VAE 150 块 37.68 s（0.251 s/tile） |
| 512² 4 步，TE 命中 | — | 50.6 s | Step 1 含 `pools=4.94 s`、VAE 9 块 2.56 s；Step 2 起 ETA 30/25/20/15/10/5 s vs 实际 30.5/25.4/20.3/15.2/10.2/5.0 s |
| 512² 4 步，换提示词新鲜 TE | — | 71.95 s | TE 28.3 s、Step 1 `pools_ms=0`、VAE 2.53 s |
| 取消契约（`768×1360` 去噪中 `POST /cancel`） | — | 0.58 s | 停止 NPU 并回到 `idle / 已取消生成` |

- 输出稳定性：1K 与 FHD 高清并排目检无可见退化，`qkt_clip=0`、`pv_clip≤0.001`、`nan=0`；FHD 多次构建运行逐字节一致（`sha16=43b5239c74094444`）。
- 数值差异说明：FP16 Softmax 路径与 3.2.0 的 FP32 路径输出不一致，1K 对比 MAE `13.55` / PSNR `20.72 dB`，FHD 对比 MAE `10.82` / PSNR `22.25 dB`；该差异为路径固有舍入差异，不满足与 3.2.0 逐像素等价（MAE ≤ 2 或 PSNR ≥ 35 dB），但视觉并排目检无可见退化且重复运行/构建逐字节可复现。
- 证据：`artifacts/experiments/opt_fp16_1k_cold`、`opt_fp16_fhd_cold`、`opt_fp16v3_fhd_cold`、`opt_all_2k_staged`、`opt_all_512_p2`、`opt_all_512_sunflower`。
- 测试与静态检查：`python scripts/check.py` 通过；`python -m pytest -q tests` 为 **452 passed, 9 skipped**（461 collected）。`tests/test_payload.py` 已修复 Git Bash 回退探测，PowerShell 环境无需额外 PATH 也可通过。
- 性能数据来自同源码 debug 构建；非 debug release APK 已安装到测试设备并核对 `versionName=3.3.0 / versionCode=19`，未重复 FHD 长测。

## 3. 当前实现要点

- `src/apk/node/jni/at2i_fast_dit.cpp`：NNAPI Fast DiT 主体。`softmax_tile_to_u8_f16` 实现 FP16 NEON 8-lane softmax 与 FP32 求和/范围回退；`kCpuAttnThreads=4` 实现大核 NPU/小核 softmax 隔离；`up+SiTU` 保持大小核隔离；`PassWorkspace` 跨 pass 复用。
- `src/apk/node/com/at2i/node/vk/VkPipeline.java`：Fast DiT 调度、2K 分段、native heap 序列缓冲与零拷贝 `videoBuf`、VAE 双 worker/模块缓存、`computeEtaStepMs`；`isReuseStep` 仅对 8 步 turbo 且启用 LoRA 的请求启用 5-of-8 缓存。
- `src/apk/node/com/at2i/node/vk/CompiledStore.java`：W8 缓存命名归一与重建、冗余缓存清理与原始 DiT 保护。
- `src/apk/node/com/at2i/node/ModelStore.java` / `NodeServer.java`：4 步 LoRA 默认与打包释放、画廊 sidecar/收藏/删除、随机 seed、存储清理 API、分享与相册保存。
- `src/device/index.html`：重构工作台与素材库 UI，离线打包动画库。

## 4. 已知限制与后续

- FHD Prompt #2 `346.1 s` 仍未达到 300 s 目标；Prompt #1/#3 与样张各自画幅未在本版做完整 FHD 对照。
- 2K 仅验证分段 `base_steps=1, tail_steps=1` 路径；2K S4_4/S4_8/B25 与混合比例组合未全量复测。
- 8 步 turbo 的 5-of-8 缓存仅用于 8 步且启用加速 LoRA 的请求；Fast DiT 依赖 MediaTek NNAPI NPU 与原始 DiT 权重，不满足时走 Vulkan/Hexagon 路径。
- 免 Root 无法读取完整 NPU/GPU 负载与 SoC 结温；Vulkan 与既有 Hexagon 路径本版未重新做全量性能基线。

## 5. 验证命令

```powershell
python scripts\check.py
python -m pytest -q tests
```
