# android-t2i 3.3.0

`com.at2i.node` · versionCode 19 · versionName 3.3.0 · minSdk 28 · targetSdk 35

祝大家新年快乐！

本版将默认生成切到内置 4 步加速 LoRA，重构前端工作台与素材库，并完成 Fast DiT 注意力、调度与 2K 分段内存优化。

## 本版重点

### 4 步加速与 Fast DiT 运行时

- 默认加速 LoRA 切换为内置的 4 步 rank-1 LoRA（`moss_image_sft_4step_v2.0_rank1`）；构建期校验后打包入 APK，首次启动释放到模型目录，不再默认使用旧 8 步加速 LoRA。8 步 turbo 路径保留 5-of-8 缓存以兼容既有请求。
- 注意力 softmax 改为 ARMv8.2 硬件 FP16 NEON 8-lane 实现，带 FP32 求和与异常范围回退；4 个 NPU 线程独占大核，4 个 CPU softmax 线程独占小核，`up+SiTU` 继续大小核隔离。
- Fast DiT 序列缓冲迁移到 native heap，`videoBuf` 改为零拷贝切片，cond/uncond 串行复用缓冲；2K 分段（`base_steps=1, tail_steps=1, base_cfg=2.5, tail_cfg=1.0`）零 OOM 跑通。
- 新鲜 TE 期间异步预编译 W8 池（`pools_ms=0`）；VAE 使用双常驻 worker、复用输入缓冲与跨次模块缓存（保持 `stride=16` 无损）；Step 1 ETA 剥离池编译尖峰，Step 2 起误差 ≤ 0.5 s。
- 取消请求会立即中止 Fast DiT 的 NNAPI 计算并回到 idle；`CPU_ALLOWED = false` 保持不变，NPU/Vulkan 失败直接报错，不回退 CPU。

### 工作台与素材库

- 工作台重构为画布 + 底部抽屉 + 进度条 + 瀑布流画廊，离线打包动画库；支持灯箱查看完整提示词、复制、复现与删除。
- 新增随机 seed 生成并回传；生成结果只落应用画廊并写 sidecar 元数据，支持收藏、复现、删除、显式保存到系统相册与系统分享（通过缓存目录 ContentProvider 分享，不提前写入相册）。
- 新增设备存储查看与回收：清理冗余 W8 缓存与未使用 Vulkan DiT 分片，同时保护原始 DiT 权重。
- 交互修复：分批抽卡上限 4 张、远程节点连接前校验、自定义 CFG 模式自动分段避免 4 步 LoRA 双重 CFG、返回手势拦截、参数下拉锚定与弹层对比度调整。

## API 性能

设备：`25060RK16C` · SoC `MT6991` · NNAPI Fast DiT（`nnapi_fast_dit`，`w4a8_g128`）· MOSS-Image · 4 步 rank-1 LoRA · `steps=4`、`cfg=1.0`、`seed=42`、`accel=turbo`。通过 `/v1/images/generations` 异步提交，输出 `pixel_healthy=true`。

| 配置 | 优化前基线（`5728117`） | 本版 | 变化 | 输出一致性 |
| --- | ---: | ---: | ---: | --- |
| 768×1360 1K，冷启新鲜 TE | 164.6 s | **143.2 s** | −21.4 s / −13% | 同配置重复运行一致；与基线并排目检无可见退化 |
| 1088×1920 FHD，冷启新鲜 TE | 413.5 s | **346.1 s**（复跑 346.8 s） | −67.3 s / −16.3% | 多次构建运行逐字节一致（`sha16=43b5239c74094444`）；与基线并排目检无可见退化 |

1K 分项：TE 24.3 s、DiT 103.2 s、VAE 14.2 s；pass 24.1–24.4 s，`attn_core` 12.2–12.6 s（−25%），softmax 16.6–17.7 s（−63%），`pools_ms=0`。FHD 分项：TE 24.9 s、DiT 286.3 s、VAE 33.4 s；Step 1 `attn_core` 43.4 s（−27%），softmax 71.4 s（−60%），NPU 利用率 97.8%；`qkt_clip=0`、`pv_clip≤0.001`、`nan=0`。

2K 分段 `1328×2048` 零 OOM：TE 50.6 s、总耗时 698.4 s、峰值剩余内存 3.47 GB、`w8_switch_ms=164 ms`、VAE 150 块 37.68 s（0.251 s/tile）。512² 4 步（TE 命中）50.6 s；换提示词新鲜 TE 71.95 s，Step 2 起 ETA 误差 ≤ 0.5 s。取消契约：去噪中途 `POST /cancel` 0.58 s 内停止 NPU 并回到 idle。性能数据来自同源码 debug 构建；非 debug release APK 已安装并核对版本，未重复长测。

## 校验

```powershell
python scripts\check.py
python -m pytest -q tests
```

`452 passed, 9 skipped`。APK 为非 debug 构建，versionCode 19 / versionName 3.3.0，签名校验通过；release APK 已安装到测试设备并核对版本。

SHA-256 见同目录 `SHA256SUMS.txt`。安装：

```powershell
powershell -File scripts\install-apk.ps1 -Apk artifacts\release\at2i-3.3.0.apk
```

## 已知限制

- FHD Prompt #2 为 346.1 s，仍未达到 300 s 目标；Prompt #1/#3 与样张各自画幅未在本版做完整 FHD 对照；2K 仅验证分段 `base_steps=1, tail_steps=1` 路径，2K S4_4/S4_8/B25 与混合比例组合未全量复测。
- FP16 Softmax 与 3.2.0 的 FP32 Softmax 路径存在数值舍入差异，输出与 3.2.0 非逐字节一致；已通过 1K/FHD 高清并排目检确认无明显退化，同配置重复运行与重复构建逐字节可复现。
- 8 步 turbo 的 5-of-8 缓存仅用于 8 步且启用加速 LoRA 的请求；Fast DiT 依赖 MediaTek NNAPI NPU 与原始 DiT 权重，不满足条件时走原有 Vulkan/Hexagon 路径。
- 免 Root 无法读取完整 NPU/GPU 负载与 SoC 结温；Vulkan 与既有 Hexagon 路径本版未重新做全量性能基线。
- 本版未引入 Linux 构建环境，也未启用 LiteRT/Neuron SDK 的 AOT 路线。
