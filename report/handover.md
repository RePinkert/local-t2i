# MOSS-Image 平板部署 — 交接

设备：小米平板 `b0b9a45b`（SM8750P / Adreno 830 / Hexagon HTP v79，免 root）
宿主：Windows 工作区 + WSL `~/sdcpp`（sd.cpp `f93d45b` + ggml `a30080c`）
最近一次更新：2026-12-04

## 0. 状态卡（先看这一节，其余按需查）

| 问题 | 答案 |
| --- | --- |
| 能跑什么 | `sd-cli9`（HTP）+ `MOSS-Image-SFT-Q4_K.gguf`，1024² / 16 步 / cfg3 / CFG 区间 / NPU |
| 当前数字 | **351~372 s 端到端**（短 prompt，冷态 351 s / 暖态 372 s，采样 257~278 s + VAE 87 s），同 seed 逐字节可复现 |
| 硬标准 | **≤400 s**。达不到就换手段，不降标准 |
| 什么绝对不能用 | `moss_sft_q4_0.gguf`（已删，画质是方块马赛克）；Vulkan 后端；`--max-vram`；`--lora-apply-mode immediately` |
| 文本编码 | 已验证可上 NPU：长 prompt 72.4 s → 14.7 s（cond+uncond），**`te=HTP0` 为推荐配置**（见 §3、`spike.md`） |
| 长 prompt 端到端 | 513 s → **415 s**（2425 字节 prompt，1024² / 16 步 / cfg3 / CFG 区间 / te=HTP0），仍差 15 s |
| 电源档位 | 已 16 步交替复测：数字 `6` 无效；暖态下 `burst`（372 s）、`sustained_high_performance`（372 s）、`high_performance`（372/380 s）无收益，冷态 `burst` 更快（351 s），保持默认即可 |
| APK 与 LoRA | 已全部对齐 NPU（移除 Vulkan 分片与 `--max-vram`，默认 `te=HTP0`，`LoraCheck` 校验 + `+3.35 s/步` 代价 + 失败去 LoRA 重试 + 结果提示），已签出 `artifacts/at2i.apk`（54.4 MB）；待用户在解锁平板屏幕确认安装 |
| QNN 支线 | **DiT 已关闭 / VAE 端到端实测大胜**：DiT 单层 FP16 慢 5.26 倍；但自编 101 KB `qnn-vae-dec` 实测 1024² 完整解码 + 原始 RGB 稀疏质检 + PNG 落盘仅 **1.87 s（256 FP16） / 2.81 s（512 FP16）**（CPU 为 68~87 s，提速 30×~46×），256² 单块对照 CPU `MAE 0.0199/255, PSNR 65.13 dB`，4 步 LoRA 端到端 **135 s → 68 s**（详见 `spike.md` 第七轮） |
| 下一步主线 | 把 `sd-cli9-lat` + `qnn-vae-dec` + `vae_dec_256_fp16_v79.bin` 接进 APK（顺带去 Base64、异步落相册、调低 5500 MB 阈值）→ 逐元素融合（§7.4） |

## 1. 硬标准与验收

- **≤400 s 是硬线**。所有优化都是被它逼出来的，不接受「先跑起来再说」。
- 画质判据：有效海边灯塔图；同 seed 同 prompt 重跑 MAE ≤ 2/255 或 PSNR ≥ 35 dB；全黑/全灰/单色判失败。
- 证据只认进程表、端口、HTTP 响应与像素统计，截图不算。

## 2. 现在的资产

### 设备（`/data/local/tmp`）

```
sdhx/sd-cli9              # HTP 运行时（当前唯一正式二进制）
sdhx/sd-cli10             # HTP + Vulkan + OpenCL 三后端（对照用）
sdhx/libggml-htp-v79.so   # DSP 侧骨架，与宿主二进制同树构建，版本必须配对
sdhx/libOpenCL.so         # 从 /vendor/lib64 拉取
bench/moss/MOSS-Image-SFT-Q4_K.gguf     3.1 G   主权重（清单正牌）
bench/moss/Qwen3.5-9B-UD-IQ2_XXS.gguf   2.9 G   文本编码器（CPU 侧跑）
bench/moss/flux2-vae_small.safetensors  238 M   VAE（CPU 解码）
bench/moss/tokenizer.json               19 M
bench/moss/lora/moss_sft_4step_rank_64_lora.safetensors  594 M  4 步蒸馏 LoRA
bench/run_hp.sh           # 方形跑分：run_hp.sh TAG SIZE STEPS CFG [extra]
bench/run_any.sh          # 任意长宽：run_any.sh TAG W H STEPS CFG [extra]
```

**骨架与二进制必须同源**：换 `sd-cli` 就要一起换 `libggml-htp-v79.so`，否则 DSP 报 `dsp-rsp INVAL-PARAMS`。

### 宿主（`artifacts/`，不进版本库）

- 二进制：`sd-cli-htp-fix`（= 设备 `sd-cli9`）、`sd-cli-all3`（三后端）、`sd-cli-newocl`（OpenCL 基线）、`test-backend-ops-multi`
- 图像：见 §9
- 脚本：`run_hp.sh`、`run_any.sh`、`build_htp_sdcli.sh`、`run_sched_sweep.sh`、`run_vae_*.sh`、各轮 `fix_*.py`
- 补丁：`scripts/patches/0008-npu-weight-layout-flags-and-plan-cache.patch`

## 3. 怎么跑

### 默认配置（390 s）

```sh
cd /data/local/tmp/sdhx && export LD_LIBRARY_PATH=.
export GGML_HEXAGON_LIBHTP_DIR=/data/local/tmp/sdhx
M=/data/local/tmp/bench/moss
am kill-all
./sd-cli9 --diffusion-model $M/MOSS-Image-SFT-Q4_K.gguf \
  --llm $M/Qwen3.5-9B-UD-IQ2_XXS.gguf --vae $M/flux2-vae_small.safetensors \
  --tokenizer $M/tokenizer.json --prompt-file $M/prompt.txt \
  --diffusion-fa --cfg-scale 3 --steps 16 -W 1024 -H 1024 --seed 42 \
  --backend diffusion=HTP0,te=HTP0,vae=cpu \
  --tensor-type-rules "^vae\.=f16" \
  --extra-sample-args "guidance_schedule=3x7+1x9" \
  -o $M/out.png --log-level info
```

### 参数为什么是这几个

| 参数 | 作用 | 不用的后果 |
| --- | --- | --- |
| `GGML_HEXAGON_POWER_MODE` | **无需设置（默认 `burst` 最优）**：当前 `sd-cli9` 只认名字，数字 `6` 会打印 `unknown` 并回落 `burst`。1024²/16 步交替两轮实测：暖态（33.9 ℃）下 `burst` 372 s、`sustained_high_performance` 372 s、`high_performance` 372/380 s，冷态 `burst` 351 s | 传数字无效，切 sustained 无收益 |
| `te=HTP0` | 文本编码上 NPU，长 prompt 省约 57 s | `te=cpu` 长 prompt 光编码 70 s |
| `guidance_schedule=3x7+1x9` | 前 7 步带引导、后 9 步 cfg1，**后段 neg 分支真的被跳过** | 全引导 477 s；全 cfg1 画质崩 |
| `--tensor-type-rules "^vae\.=f16"` | VAE 权重 f16 | 与 f32 产物逐像素一致，只慢 5% |
| `--diffusion-fa` | 强制 flash attention | 768² 上开 13.9 s/步、不开 27.5 s/步 |
| 不传 `--max-vram` | 让引擎自动 fit | 显式给值会每步重新流式加载，第 3 步崩成纯白 |

### 其它已验证基线

| 配置 | 端到端 | 备注 |
| --- | --- | --- |
| 16 步 / cfg3 / 全引导 | 477 s | 画质基准，超线 |
| 16 步 / cfg1 | 287 s | 发红起颗粒，不合格 |
| 长 prompt（2000+ 字符） | 513 s | 其中文本编码 59 s |
| 256² / 4 步 | 16 s | 与不分段参考逐像素一致，可做冒烟 |
| 4 步 LoRA | 155 s | **当时配的是已删的 Q4_0**；换 Q4_K 未验证 |

## 4. 时间账（改哪里能省多少）

一次 DiT 前向（1024²、Q4_K）约 12.3 s，NPU 侧拆开：

| 项 | 时间 | 占比 |
| --- | --- | --- |
| 逐元素算子（1750 次） | 5.4 s | 45% |
| 矩阵乘（169 次，已到硬件峰值 10.33 TF） | 3.9 s | 33% |
| Flash attention（44 次，3.5 TF） | 2.6 s | 21% |

- **VAE 92 s 是 CPU 硬成本**：GPU OpenCL 160 s 且失败、Vulkan 崩、NPU 分块 153~244 s、q8_0 只快 3%。
- **文本编码**（cond+uncond 两张图合计）：`te=cpu` 短 prompt 6.5~6.9 s、长 prompt 58~72 s；`te=HTP0` 短 prompt 4.4~4.7 s、长 prompt 14.0~16.8 s。短 prompt 只省约 2 s，长 prompt 省约 57 s。
- 逐段瀑布与主机侧开销见 `report/pipeline.md`。

## 5. 已知缺陷（踩之前先看这里）

- **`--max-vram` 多步崩坏**：显式给值会每步重新流式加载，256² 上任何取值都在第 3 步崩成纯白；自动 fit 正常。这是换更大模型时的第一个拦路虎。
- **Q4_K 挤占 RAM**：比 Q4_0 多占约 160 MB，1024² 的 VAE 工作区要 5.24 GB，内存吃紧时报 `RAM graph capacity exceeded`。兜底 `--vae-tiling --vae-tile-size 512`，但 VAE 从 102.5 s 涨到 199.7 s。
- **LoRA 只能运行时应用**：`--lora-apply-mode immediately` 会撞上 hexagon 不支持 `CPY` 算子而 abort（`ggml-backend.cpp:1369`）。运行时应用实测 **+3.35 s/步**。
- **热漂移 ±15%**：任何 A/B 都要交替跑、看多次，否则会把噪声当收益。
- **不要在 `adb shell` 里传带空格或引号的 grep 模式**，会被拆坏；把脚本 push 上去再跑。
- **WSL 的 `$HOME` 有时会变成 `C:Users28174`**，脚本里一律写死 `/home/xr3`。
- **改 `GGML_CPU_ARM_ARCH` 会改变出图**：armv8.2+fp16+dotprod 只让文本编码快 8.7%，却让同 seed 的图对旧产物 MAE 3.0，为可复现性保持基线编译。

## 6. 三块算力的实测排序（选路线前先看）

`test-backend-ops perf -o MUL_MAT`，形状 m=4096 n=512 k=14336：

| 后端 | q4_0 | f16 |
| --- | --- | --- |
| HTP0（NPU） | **10.33 TF** | 7.94 TF |
| GPUOpenCL（Adreno） | 2.19 TF | 719 GF |
| Vulkan0（Adreno） | 110 GF | 138 GF |

NPU 比 OpenCL 快 4.7 倍、比 Vulkan 快 94 倍。Vulkan 在这台驱动上还会崩，**不要再投入**。

## 7. 下一阶段主线

### 7.1 APK 接 NPU（代码与打包已完成，待解锁屏幕装机）

`ModelStore.java`、`NodeServer.java`、`LoraCheck.java`、`NpuPlan.java` 与 `src/device/index.html` 已完全对齐 NPU（默认 `htp` + `te=HTP0` + `guidance_schedule=3x7+1x9`，移除 Vulkan 分片与「分片显存预算」旋钮，拒绝 CPU 与 Vulkan 请求，保留 `CPU_ALLOWED = false`）。应用域 `/devices` 已验证可访问 `HTP0 (domain=cdsp:3)`；已签出 `artifacts/at2i.apk`（54.4 MB，含 stripped `sd-cli9` 与同源 `libggml-htp-v79.so`），`adb install` 遇 HyperOS `INSTALL_FAILED_USER_RESTRICTED`，需在解锁平板屏幕上点确认后实机跑一次 256² 冒烟与 LoRA 验收。

### 7.2 文本编码上 NPU（已验证，成立）

`--backend diffusion=HTP0,te=HTP0,vae=cpu` 直接可用：无需改源码，TE 与 DiT 依次进出 DSP 窗口，没有撞 vmem 上限，DiT 阶段不受拖累。长 prompt 文本编码 72.4 s → 14.7 s（降 80%），1024² / 16 步长 prompt 端到端 513 s → 415 s。判据（降一半以上）对长 prompt 成立，对短 prompt 不成立（省约 2 s，但无副作用）。数据与日志见 `spike.md` 的「文本编码上 NPU」一节。APK 的耗时预估与文案以此为准。

### 7.3 LoRA 开放接口

像 ComfyUI 那样让用户自带 LoRA，放在 `models/loras/`，UI 可选、可调强度。已有的底子：`--lora-model-dir` + prompt 里的 `<lora:name:strength>`，`ModelStore.loras()` 已经指向该目录。

必须结构化处理，不能只是一句免责声明：

1. **运行前**：扫 LoRA 张量名与当前底座比对，不匹配直接拒绝并说明原因（拿别的模型的 LoRA 会白图或崩进程）。
2. **预计代价**：界面显示「应用后约 +3.35 s/步」，16 步就是 +54 s。
3. **失败回退**：生成失败时**去掉 LoRA 重试**，不是回退 CPU（红线见 `AGENTS.md`）。
4. **生成后提醒**：如果本次是「去 LoRA 重试」的结果，明确告诉用户这次没用上 LoRA。

允许用户跑，但要让用户知道自己在跑什么。

### 7.4 逐元素融合（实验性，仍要做）

即使不为达标也要做，因为它是对高通 NPU 最有价值的一课：45% 的单步时间花在 1750 个逐元素算子上，每个都要把 50 MB 的激活全量读写一遍。目标是让 `x*(1+scale)+shift` 这类链式运算只走一趟。

入口：`ggml/src/ggml-hexagon/htp-fusion.cpp`、`htp-kparams.cpp`。现有框架已支持同算子链融合（`fuse_binary_nx`），缺的是广播（逐通道 scale/shift）这一档。

### 7.5 实验支线：QNN 能不能顶替 DiT 的执行层（已实测关闭）

用 QAIRT 2.42.0.251225 将完整单层 MOSS DiT（`[1, 64, 64, 3072]`，Attention + RoPE + RMSNorm + AdaLN + SwiGLU FFN）编译为纯 HTP v79 FP16 context binary（230 MB，75 算子，0 CPU 回退，8 MB VTCM，`O=3`），实机 `qnn-net-run`（5 次 `burst` 平均）耗时 **1,540.7 ms/层**，比 ggml-hexagon 的 **293 ms/层** 慢 **5.26 倍**（不达 ≥1.6 倍判据）。根因：无 Flash Attention（`Softmax_0` 占 427.8 ms，单层 DDR 读写 9.3 GB）、FP16 线性层仅 ~1.8 TF（对比 ggml Q4_K 10.33 TF）、25~67 MB 激活远超 8 MB VTCM 导致大量 spill/fill。按判据关闭支线，详细剖面见 `report/spike.md`。

## 8. 源码树与构建

- `~/sdcpp`（唯一有效树）：`build/` 是 HTP 版，`build-ocl/` OpenCL，`build-vk/` Vulkan（仅对照），`build-multi/` 三后端 + `test-backend-ops`。
- 本地改动集中在 `ggml/src/ggml-hexagon/`，已导出为 `scripts/patches/0008-...patch`。核心是三个真 bug：
  1. 权重重新上传后旧 TILED 标记还在，repack 被跳过，NPU 把裸字节当 tile 读；
  2. 标记表以 `ggml_tensor*` 为键，同一份字节换个 tensor 对象就丢标记，改成（数据地址, 张量名）双键；
  3. 节点计划缓存按 `graph->uid` 跨步复用，分段加载换地址后指向旧内存，加了权重代次作废机制。
- 重建：`artifacts/build_htp_sdcli.sh`（只重链 sd-cli）。**新构建目录会因 Hexagon SDK 的 `PREBUILT_LIB_DIR` 为空而配置失败，必须复用已配置好的 `build/`**。

## 9. 工程门禁

```sh
python scripts/check.py          # 静态检查：注释、文档预算、卫生
python -m pytest -q tests        # 246 passed, 23 skipped, 约 24 s
```

`git config core.hooksPath hooks` 已设，提交会自动跑这两条。文档约束：`report/*.md` 每个文件 ≤64 KiB，禁止勾叉标记与本机绝对路径。

## 10. 结果索引

| 结论 | 产物 |
| --- | --- |
| 当前最佳 390 s | `qk_lighthouse_390s.png` |
| 同配置 8 步引导 416 s | `qk_lighthouse_416s.png` |
| 全引导 477 s（画质基准） | `htp_1024_16step_cfg3_best.png` |
| cfg1 287 s（不合格） | `htp_1024_16step_cfg1.png` |
| 4 步 LoRA 155 s | `htp_lora4_1024.png` |
| Q4_0 与 Q4_K 的关键对照 | `q0_512.png` / `qk_512.png` |
| 拼贴海报 prompt | `qk_poster_1024_sched.png`、`new_poster_768x1024.png` |
| 二次元 prompt | `anime_1024_s42.png`、`anime_1024_s1234.png` |
| NPU 正确性（256² 逐像素一致） | `ab_htp256.png` |
| FHD 1216×1664 4 步 LoRA 纯 NPU 163 s | `GGML_HEXAGON_MBUF=1G,1G`（`VmHWM=2.96 GiB`，`MemAvailable min=1.31 GiB`，QNN VAE 4.29 s） |
| OpenCL 旧基线 | `newocl1024_16step.png`、`lora4_1024.png` |

历史实测过程见 `report/spike.md`（NPU 时期）与 `report/spike-gpu-era.md`（GPU / Vulkan 时期）。
